package com.payshield.app

import android.content.Context

/** App settings. Defaults suit the Android emulator talking to the backend on the same computer. */
object Prefs {
    /** 10.0.2.2 is the computer running the emulator. On a real phone use the computer's Wi-Fi IP. */
    const val DEFAULT_SERVER = "http://10.0.2.2:8000"

    /** A user from the synthetic dataset, so the server has a payment history for the demo. */
    const val DEFAULT_USER = "U0465"
    const val DEFAULT_DEVICE = "D0465"

    /** How long a pre-payment check may take before the app fails open (guide 7.2 e: about 1 second).
     *  One deadline for the whole check, enforced in Api.withDeadline. */
    const val CHECK_TIMEOUT_MS = 1500

    private fun sp(c: Context) = c.getSharedPreferences("payshield", Context.MODE_PRIVATE)

    fun server(c: Context): String = (sp(c).getString("server", DEFAULT_SERVER) ?: DEFAULT_SERVER).trimEnd('/')
    fun userId(c: Context): String = sp(c).getString("user", DEFAULT_USER) ?: DEFAULT_USER
    fun deviceId(c: Context): String = sp(c).getString("device", DEFAULT_DEVICE) ?: DEFAULT_DEVICE
    fun hindi(c: Context): Boolean = sp(c).getBoolean("hindi", false)

    /** UPI app chosen in Settings (one of UpiApps.NAMES), or null for "automatic". */
    fun upiApp(c: Context): String? = sp(c).getString("upi_app", null)?.takeIf { it in UpiApps.NAMES }

    /** UPI app the user picked under "Pay anyway" last time, or null. */
    fun lastApp(c: Context): String? = sp(c).getString("last_app", null)?.takeIf { it in UpiApps.NAMES }

    fun setLastApp(c: Context, name: String) {
        sp(c).edit().putString("last_app", name).apply()
    }

    // ---- sign-in (the token is sent as "Authorization: Bearer <token>" with every call) ----
    fun token(c: Context): String? = sp(c).getString("token", null)
    fun signedIn(c: Context): Boolean = token(c) != null
    fun email(c: Context): String = sp(c).getString("email", "") ?: ""
    fun name(c: Context): String = sp(c).getString("name", "") ?: ""
    fun role(c: Context): String = sp(c).getString("role", "user") ?: "user"

    fun signIn(c: Context, server: String, token: String, email: String, name: String, role: String, upiUser: String) {
        val e = sp(c).edit()
            .putString("server", server.trim().trimEnd('/').ifEmpty { DEFAULT_SERVER })
            .putString("token", token).putString("email", email).putString("name", name).putString("role", role)
        if (upiUser.isNotBlank()) e.putString("user", upiUser)
        e.apply()
    }

    fun signOut(c: Context) {
        sp(c).edit().remove("token").remove("email").remove("name").remove("role").apply()
    }

    fun save(c: Context, server: String, user: String, device: String, hindi: Boolean, upiApp: String?) {
        sp(c).edit()
            .putString("server", server.trim().ifEmpty { DEFAULT_SERVER })
            .putString("user", user.trim().ifEmpty { DEFAULT_USER })
            .putString("device", device.trim().ifEmpty { DEFAULT_DEVICE })
            .putBoolean("hindi", hindi)
            .putString("upi_app", upiApp?.takeIf { it in UpiApps.NAMES })
            .apply()
    }
}
