package com.payshield.app

/** Colours and headlines for the risk bands, shared by the risk card and the notifications. */
object Risks {
    fun color(band: String): Int = when (band) {
        "High", "Critical" -> R.color.risk_high
        "Medium" -> R.color.risk_medium
        "Low" -> R.color.risk_low
        else -> R.color.risk_unknown
    }

    fun headline(band: String, severity: String): Int = when {
        severity == "Critical" -> R.string.head_critical
        band == "High" -> R.string.head_high
        band == "Medium" -> R.string.head_medium
        else -> R.string.head_low
    }
}
