package com.payshield.app

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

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

/** Plain HttpURLConnection + org.json, so the app needs no extra libraries. Call it off the main thread. */
class Api(private val base: String) {

    fun precheck(
        userId: String, payee: String, payeeName: String?, amount: Double, channel: String,
        app: String?, deviceId: String?, text: String? = null, timeoutMs: Int = Prefs.CHECK_TIMEOUT_MS,
    ): Outcome = call {
        val body = JSONObject()
            .put("user_id", userId).put("payee_vpa", payee).put("amount", amount).put("channel", channel)
        payeeName?.let { body.put("payee_name", it) }
        app?.let { body.put("app", it) }
        deviceId?.let { body.put("device_id", it) }
        text?.let { body.put("text", it) }
        Risk.parse(post("/api/precheck", body, timeoutMs))
    }

    fun analyzeSms(text: String, sender: String?, userId: String, timeoutMs: Int = 5000): Outcome = call {
        val body = JSONObject().put("sms_text", text).put("user_id", userId)
        sender?.let { body.put("sender_header", it) }
        Risk.parse(post("/api/analyze-sms", body, timeoutMs))
    }

    /** What the user did after the warning: cancelled / paid_anyway / ignored / reported. Best effort. */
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
            throw IOException("Server answered $code ${err.take(120)}")
        }
        return c.inputStream.bufferedReader().readText()
    }

    private fun open(method: String, path: String, timeoutMs: Int): HttpURLConnection =
        (URL(base + path).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = timeoutMs
            readTimeout = timeoutMs
        }
}
