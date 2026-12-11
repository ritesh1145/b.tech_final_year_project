package com.payshield.app

import android.net.Uri

/** A UPI payment link or QR code: upi://pay?pa=payee@bank&pn=Name&am=500&tn=note (NPCI deep-link format). */
data class UpiLink(val payee: String, val name: String?, val amount: Double?, val note: String?, val uri: Uri) {

    /**
     * The same link with the amount the user typed (a QR code or link without `am`). Every other field is kept
     * (pa, pn, tn, cu and merchant fields such as mc / tr), so the UPI app gets exactly the payment that was checked.
     * Uri.Builder URL-encodes the values again.
     */
    fun withAmount(a: Double): UpiLink {
        val b = uri.buildUpon().clearQuery()
        for (key in uri.queryParameterNames) {
            if (key == "am") continue
            for (v in uri.getQueryParameters(key)) b.appendQueryParameter(key, v)
        }
        b.appendQueryParameter("am", "%.2f".format(java.util.Locale.US, a))
        if (uri.getQueryParameter("cu") == null) b.appendQueryParameter("cu", "INR")
        return from(b.build())!!
    }

    companion object {
        fun parse(text: String?): UpiLink? = text?.trim()?.let { runCatching { from(Uri.parse(it)) }.getOrNull() }

        fun from(uri: Uri?): UpiLink? {
            if (uri == null || !uri.scheme.equals("upi", true)) return null
            val pa = uri.getQueryParameter("pa")?.trim()?.lowercase() ?: return null
            if (!pa.contains("@")) return null
            return UpiLink(
                payee = pa,
                name = uri.getQueryParameter("pn")?.takeIf { it.isNotBlank() },
                amount = uri.getQueryParameter("am")?.toDoubleOrNull(),
                note = uri.getQueryParameter("tn")?.takeIf { it.isNotBlank() },
                uri = uri,
            )
        }

        /** Builds a link for a payment typed by hand, so it can be forwarded to a UPI app the same way. */
        fun build(payee: String, amount: Double?, name: String? = null): UpiLink {
            val b = Uri.Builder().scheme("upi").authority("pay").appendQueryParameter("pa", payee.trim().lowercase())
            name?.let { b.appendQueryParameter("pn", it) }
            amount?.let { b.appendQueryParameter("am", "%.2f".format(java.util.Locale.US, it)) }
            b.appendQueryParameter("cu", "INR")
            return from(b.build())!!
        }
    }
}

/** Finds a UPI id (VPA) and an amount in free text, e.g. a collect-request notification. */
object TextScan {
    private val VPA = Regex("""[a-zA-Z0-9.\-_]{2,64}@[a-zA-Z]{2,64}""")
    private val AMOUNT = Regex("""(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)""", RegexOption.IGNORE_CASE)
    private val REQUEST = Regex("""collect|request(?:ed|ing)?\s|requested|approve|pay request|money request""",
        RegexOption.IGNORE_CASE)
    private val FINANCIAL = Regex("""upi|a/c|acct|account|debited|credited|rs\.?\s?[0-9]|inr|₹|kyc|pin|refund|request""",
        RegexOption.IGNORE_CASE)

    fun vpa(text: String): String? = VPA.find(text)?.value?.lowercase()
    fun amount(text: String): Double? = AMOUNT.find(text)?.groupValues?.get(1)?.replace(",", "")?.toDoubleOrNull()
    fun isCollectRequest(text: String): Boolean = REQUEST.containsMatchIn(text) && vpa(text) != null
    fun looksFinancial(text: String): Boolean = FINANCIAL.containsMatchIn(text)
}
