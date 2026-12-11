package com.payshield.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.provider.Telephony

/**
 * (d) Incoming bank / UPI SMS -> /api/analyze-sms. Medium or High -> a warning notification with the advice.
 * Only messages that look financial are sent; nothing is stored on the phone.
 */
class SmsReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Telephony.Sms.Intents.SMS_RECEIVED_ACTION) return
        if (!Prefs.signedIn(context)) return                 // background checks need a signed-in account
        val parts = Telephony.Sms.Intents.getMessagesFromIntent(intent) ?: return
        val bySender = parts.groupBy { it.displayOriginatingAddress.orEmpty() }
            .mapValues { (_, msgs) -> msgs.joinToString("") { it.displayMessageBody.orEmpty() } }
        val c = context.applicationContext
        val pending = goAsync()
        Thread {
            try {
                val api = Api.of(c)
                for ((sender, body) in bySender) {
                    if (body.isBlank() || !TextScan.looksFinancial(body)) continue
                    val o = api.analyzeSms(body, sender.takeIf { it.isNotBlank() }, Prefs.userId(c))
                    if (o is Outcome.Ok && o.risk.alert) {
                        Notifier.alert(c, c.getString(R.string.notif_sms, o.risk.severity), o.risk, "sms")
                    }
                }
            } finally {
                pending.finish()
            }
        }.start()
    }
}
