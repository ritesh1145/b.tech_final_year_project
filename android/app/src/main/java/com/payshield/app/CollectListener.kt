package com.payshield.app

import android.app.Notification
import android.content.pm.ApplicationInfo
import android.util.Log
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification

/**
 * (c) Collect requests. UPI apps show "X has requested Rs 5,000" as a notification; this service reads it (the user
 * grants notification access in Settings), checks the requester with /api/precheck (channel "collect") and posts a
 * warning before the user opens the request and enters the PIN.
 */
class CollectListener : NotificationListenerService() {
    private val recent = HashMap<String, Long>()
    private val debuggable get() = applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0

    private companion object { const val TAG = "PayShield" }

    override fun onNotificationPosted(sbn: StatusBarNotification) {
        if (sbn.packageName == packageName) return
        val ex = sbn.notification?.extras ?: return
        val text = listOfNotNull(
            ex.getCharSequence(Notification.EXTRA_TITLE),
            ex.getCharSequence(Notification.EXTRA_TEXT),
            ex.getCharSequence(Notification.EXTRA_BIG_TEXT),
        ).joinToString(" ")
        // Debug builds only: the wording each UPI app uses, to tune TextScan on a real phone (adb logcat -s PayShield)
        if (debuggable && TextScan.looksFinancial(text)) Log.d(TAG, "${sbn.packageName}: $text")
        if (!TextScan.isCollectRequest(text)) return
        val vpa = TextScan.vpa(text) ?: return
        val amount = TextScan.amount(text) ?: return
        val key = "$vpa|$amount"
        val now = System.currentTimeMillis()
        synchronized(recent) {                          // the same request is often posted more than once
            if ((recent[key] ?: 0L) > now - 60_000) return
            recent[key] = now
        }
        val c = applicationContext
        if (!Prefs.signedIn(c)) return                       // background checks need a signed-in account
        val app = UpiApps.nameOf(sbn.packageName) ?: UpiApps.forCheck(c)   // the UPI app that showed the request
        Thread {
            val o = Api.of(c).precheck(
                Prefs.userId(c), vpa, null, amount, "collect", app, Prefs.deviceId(c), text, timeoutMs = 5000,
            )
            if (debuggable) Log.d(TAG, "collect check $vpa $amount app=$app -> $o".take(300))
            if (o is Outcome.Ok && o.risk.alert) {
                Notifier.alert(c, c.getString(R.string.notif_collect, o.risk.severity), o.risk, "collect")
            }
        }.start()
    }
}
