package com.payshield.app

import android.content.Context
import android.content.Intent
import android.net.Uri

/**
 * Which UPI app the payment will be made with, sent as `app` to /api/precheck.
 * The model was trained with exactly these six names (a_app_* features in ml/features/build_features.py, APPS).
 */
object UpiApps {
    /** Model name -> Android package of that UPI app. */
    val PACKAGES = linkedMapOf(
        "GPay" to "com.google.android.apps.nbu.paisa.user",
        "PhonePe" to "com.phonepe.app",
        "Paytm" to "net.one97.paytm",
        "BHIM" to "in.org.npci.upiapp",
        "AmazonPay" to "in.amazon.mShop.android.shopping",
        "Cred" to "com.dreamplug.androidapp",
    )
    val NAMES: List<String> = PACKAGES.keys.toList()

    /** Used when nothing better is known (no setting, no earlier payment, no single known UPI app installed). */
    const val DEFAULT = "GPay"

    fun nameOf(pkg: String): String? = PACKAGES.entries.firstOrNull { it.value == pkg }?.key

    /** Model names of the known UPI apps installed on this phone that can open upi:// links. */
    fun installed(c: Context): List<String> {
        @Suppress("DEPRECATION")
        val pkgs = c.packageManager
            .queryIntentActivities(Intent(Intent.ACTION_VIEW, Uri.parse("upi://pay?pa=a@b")), 0)
            .map { it.activityInfo.packageName }
        return pkgs.mapNotNull { nameOf(it) }.distinct()
    }

    /**
     * The app name to send with a check, in this order:
     * 1. the app chosen in Settings;
     * 2. the app the user picked under "Pay anyway" last time;
     * 3. the only known UPI app installed;
     * 4. DEFAULT.
     */
    fun forCheck(c: Context): String =
        Prefs.upiApp(c) ?: Prefs.lastApp(c) ?: installed(c).singleOrNull() ?: DEFAULT
}
