package com.payshield.app

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException

/** The result of one check, as returned by the backend (AnalyzeResponse in backend/schemas.py). */
data class Risk(
    val predId: String,
    val band: String,                 // Low / Medium / High
    val score: Double,
    val severity: String,             // Low / Medium / High / Critical
    val categoryCode: String?,        // C1-C9
    val categoryName: String?,
    val reasons: List<String>,        // SHAP reasons that push the risk up, in plain words
    val adviceEn: List<String>,
    val adviceHi: List<String>,
    val reports: Int,                 // times other users reported this payee
    val json: String,                 // the full answer, so a notification can reopen it
) {
    val alert: Boolean get() = band == "Medium" || band == "High"

    companion object {
        fun parse(j: JSONObject): Risk {
            val cat = j.optJSONObject("category")
            val advice = j.optJSONObject("advice")
            val factors = j.optJSONArray("top_factors") ?: JSONArray()
            val reasons = (0 until factors.length()).map { factors.getJSONObject(it) }
                .filter { it.optDouble("impact", 0.0) > 0 }
                .map { it.optString("description") }
                .filter { it.isNotBlank() }
                .distinct()                     // amount and log-amount can give the same sentence
                .take(3)
            return Risk(
                predId = j.optString("id"),
                band = j.optString("risk_band", "Low"),
                score = j.optDouble("risk_score", 0.0),
                severity = j.optString("severity", j.optString("risk_band", "Low")),
                categoryCode = cat?.optString("primary")?.takeIf { it.isNotBlank() && it != "null" },
                categoryName = cat?.optString("primary_name")?.takeIf { it.isNotBlank() && it != "null" },
                reasons = reasons,
                adviceEn = advice?.optJSONArray("en").strings(),
                adviceHi = advice?.optJSONArray("hi").strings(),
                reports = j.optJSONObject("payee_reputation")?.optInt("reports", 0) ?: 0,
                json = j.toString(),
            )
        }

        private fun JSONArray?.strings(): List<String> =
            if (this == null) emptyList() else (0 until length()).map { getString(it) }
    }
}

/** Either an answer, or "couldn't verify" (no network, timeout, server error): the app then fails open. */
sealed class Outcome {
    data class Ok(val risk: Risk) : Outcome()
    data class Unverified(val why: String) : Outcome()
}

/** Plain HttpURLConnection + org.json, so the app needs no extra libraries. Call it off the main thread.
 *  Every call carries the sign-in token (Authorization: Bearer ...) if there is one. */
class Api(private val base: String, private val token: String? = null) {

    fun precheck(
        userId: String, payee: String, payeeName: String?, amount: Double, channel: String,
        app: String?, deviceId: String?, text: String? = null, timeoutMs: Int = Prefs.CHECK_TIMEOUT_MS,
    ): Outcome = withDeadline(timeoutMs) {
        val body = JSONObject()
            .put("user_id", userId).put("payee_vpa", payee).put("amount", amount).put("channel", channel)
            .put("defer_record", true)   // the server adds it to the history only if the user then pays
        payeeName?.let { body.put("payee_name", it) }
        app?.let { body.put("app", it) }
        deviceId?.let { body.put("device_id", it) }
        text?.let { body.put("text", it) }
        Risk.parse(post("/api/precheck", body, timeoutMs))
    }

    /**
     * One overall deadline for the whole check (connect + send + wait + read), not one per socket step:
     * connectTimeout and readTimeout alone could add up to twice the limit. A late answer is dropped.
     */
    private fun withDeadline(timeoutMs: Int, block: () -> Risk): Outcome {
        val f = POOL.submit<Outcome> { call(block) }
        return try {
            f.get(timeoutMs.toLong(), TimeUnit.MILLISECONDS)
        } catch (e: TimeoutException) {
            f.cancel(true)
            Outcome.Unverified("The check took too long")
        } catch (e: Exception) {
            Outcome.Unverified(e.message ?: "Check failed")
        }
    }

    companion object {
        /** Runs the network calls whose deadline is enforced from the outside. */
        private val POOL = Executors.newCachedThreadPool()

        /** The API for the server and account saved in the app. */
        fun of(c: android.content.Context) = Api(Prefs.server(c), Prefs.token(c))
    }

    /** Thrown for "sign in again" (401): the token expired or was revoked. */
    class SignedOut(msg: String) : IOException(msg)

    // ---- accounts ----
    /** Sign in or create an account. Returns the server's {token, user}; throws with the server's message. */
    fun signIn(email: String, password: String): JSONObject =
        JSONObject(send("POST", "/api/auth/login", JSONObject().put("email", email).put("password", password), 8000))

    fun register(email: String, password: String, name: String, upiUser: String, device: String): JSONObject =
        JSONObject(send("POST", "/api/auth/register", JSONObject().put("email", email).put("password", password)
            .put("name", name).put("upi_user_id", upiUser).put("device_id", device), 8000))

    fun updateProfile(upiUser: String, device: String): Boolean = runCatching {
        send("POST", "/api/auth/me", JSONObject().put("upi_user_id", upiUser).put("device_id", device), 4000)
    }.isSuccess

    fun signOut() {
        runCatching { send("POST", "/api/auth/logout", JSONObject(), 3000) }
    }

    fun analyzeSms(text: String, sender: String?, userId: String, timeoutMs: Int = 5000): Outcome = call {
        val body = JSONObject().put("sms_text", text).put("user_id", userId)
        sender?.let { body.put("sender_header", it) }
        Risk.parse(post("/api/analyze-sms", body, timeoutMs))
    }

    /** What the user did after the check: cancelled / paid / paid_anyway / ignored / reported. Best effort. */
    fun action(predId: String, action: String) {
        runCatching { send("POST", "/api/predictions/$predId/action", JSONObject().put("action", action), 3000) }
    }

    fun reportVpa(vpa: String, userId: String, reason: String): Boolean = runCatching {
        send("POST", "/api/report-vpa", JSONObject().put("vpa", vpa).put("user_id", userId).put("reason", reason), 3000)
    }.isSuccess

    /** Short status line for the home screen, or null if the server cannot be reached. */
    fun health(): String? = runCatching {
        val c = open("GET", "/api/health", 3000)
        val j = JSONObject(c.inputStream.bufferedReader().readText())
        val pre = j.optJSONObject("precheck")
        val store = pre?.optJSONObject("feature_store")?.optString("state") ?: "?"
        "Connected · data ${j.optString("config", "?").removePrefix("config_").removeSuffix(".yaml")} · " +
            "precheck ${pre?.optString("version") ?: "not loaded"} · feature store $store"
    }.getOrNull()

    private fun call(block: () -> Risk): Outcome = try {
        Outcome.Ok(block())
    } catch (e: java.net.SocketTimeoutException) {
        Outcome.Unverified("The check took too long")
    } catch (e: IOException) {
        Outcome.Unverified(e.message ?: "No connection to the server")
    } catch (e: Exception) {
        Outcome.Unverified(e.message ?: "Unexpected answer from the server")
    }

    private fun post(path: String, body: JSONObject, timeoutMs: Int): JSONObject =
        JSONObject(send("POST", path, body, timeoutMs))

    private fun send(method: String, path: String, body: JSONObject, timeoutMs: Int): String {
        val c = open(method, path, timeoutMs)
        c.doOutput = true
        c.setRequestProperty("Content-Type", "application/json")
        c.outputStream.use { it.write(body.toString().toByteArray()) }
        val code = c.responseCode
        if (code !in 200..299) {
            val err = c.errorStream?.bufferedReader()?.readText().orEmpty()
            val detail = runCatching { JSONObject(err).optString("detail") }.getOrNull()?.takeIf { it.isNotBlank() }
            if (code == 401 && !path.startsWith("/api/auth/")) throw SignedOut("Please sign in again")
            throw IOException(detail ?: "Server answered $code ${err.take(120)}")
        }
        return c.inputStream.bufferedReader().readText()
    }

    private fun open(method: String, path: String, timeoutMs: Int): HttpURLConnection =
        (URL(base + path).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            token?.let { setRequestProperty("Authorization", "Bearer $it") }
            connectTimeout = timeoutMs
            readTimeout = timeoutMs
        }
}
