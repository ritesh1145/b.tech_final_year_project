package com.payshield.app

import android.content.Intent
import android.os.Bundle
import android.text.InputType
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.card.MaterialCardView
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.Executors

/**
 * The risk screen. Opened by
 *  - a tapped upi:// link (the app is registered for the scheme)   -> channel "link"
 *  - a scanned QR code or a payment typed on the home screen       -> channel "qr" / "manual"
 *  - a pasted SMS on the home screen                               -> /api/analyze-sms
 *  - a background warning notification (SMS or collect request)    -> shows the stored answer
 * For payments it calls /api/precheck, shows level, reasons, fraud type and advice, then forwards the payment to
 * a UPI app only if the user continues. It fails open: no answer within 1.5 s -> "couldn't verify, be careful".
 */
class PayCheckActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_UPI = "upi"
        const val EXTRA_CHANNEL = "channel"
        const val EXTRA_SMS = "sms"
        const val EXTRA_RESULT_JSON = "result_json"
        const val EXTRA_SOURCE = "source"
    }

    private val io = Executors.newSingleThreadExecutor()
    private var link: UpiLink? = null
    private var risk: Risk? = null
    private var payee: String? = null

    private lateinit var title: TextView
    private lateinit var sub: TextView
    private lateinit var progress: ProgressBar
    private lateinit var progressText: TextView
    private lateinit var card: MaterialCardView
    private lateinit var headline: TextView
    private lateinit var scoreLine: TextView
    private lateinit var reasons: TextView
    private lateinit var advice: TextView
    private lateinit var reports: TextView
    private lateinit var unverified: TextView
    private lateinit var btnCancel: Button
    private lateinit var btnContinue: Button
    private lateinit var btnReport: Button

    private val api get() = Api(Prefs.server(this))

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_pay_check)
        title = findViewById(R.id.payTitle)
        sub = findViewById(R.id.paySub)
        progress = findViewById(R.id.progress)
        progressText = findViewById(R.id.progressText)
        card = findViewById(R.id.riskCard)
        headline = findViewById(R.id.headline)
        scoreLine = findViewById(R.id.scoreLine)
        reasons = findViewById(R.id.reasons)
        advice = findViewById(R.id.advice)
        reports = findViewById(R.id.reports)
        unverified = findViewById(R.id.unverified)
        btnCancel = findViewById(R.id.btnCancel)
        btnContinue = findViewById(R.id.btnContinue)
        btnReport = findViewById(R.id.btnReport)

        btnCancel.setOnClickListener { record("cancelled"); finish() }
        btnContinue.setOnClickListener { onContinue() }
        btnReport.setOnClickListener { onReport() }

        val stored = intent.getStringExtra(EXTRA_RESULT_JSON)
        val sms = intent.getStringExtra(EXTRA_SMS)
        when {
            stored != null -> showStored(stored, intent.getStringExtra(EXTRA_SOURCE) ?: "")
            sms != null -> checkSms(sms)
            else -> startPaymentCheck()
        }
    }

    override fun onDestroy() {
        io.shutdown()
        super.onDestroy()
    }

    // ---------------- payments ----------------
    private fun startPaymentCheck() {
        val l = UpiLink.from(intent.data) ?: UpiLink.parse(intent.getStringExtra(EXTRA_UPI))
        if (l == null) {
            title.setText(R.string.not_upi)
            sub.text = intent.dataString ?: intent.getStringExtra(EXTRA_UPI).orEmpty()
            progress.visibility = View.GONE
            progressText.visibility = View.GONE
            btnContinue.visibility = View.GONE
            btnReport.visibility = View.GONE
            btnCancel.setText(R.string.close)
            return
        }
        link = l
        payee = l.payee
        val amount = l.amount
        if (amount == null || amount <= 0) askAmount(l) else runPrecheck(l, amount)
    }

    /** A QR code or link without an amount (shop QR codes often have none): ask before checking. */
    private fun askAmount(l: UpiLink) {
        val input = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            hint = getString(R.string.hint_amount)
        }
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.ask_amount, l.name ?: l.payee))
            .setView(input)
            .setPositiveButton(R.string.check) { _, _ ->
                val a = input.text.toString().toDoubleOrNull()
                if (a == null || a <= 0) finish() else {
                    link = l.withAmount(a)          // forwarded later with this amount and all original fields
                    runPrecheck(link!!, a)
                }
            }
            .setNegativeButton(R.string.cancel) { _, _ -> finish() }
            .setCancelable(false)
            .show()
    }

    private fun runPrecheck(l: UpiLink, amount: Double) {
        val channel = intent.getStringExtra(EXTRA_CHANNEL) ?: "link"
        title.text = getString(R.string.paying, l.name ?: l.payee)
        sub.text = getString(R.string.pay_sub, l.payee, money(amount), getString(channelLabel(channel)))
        val user = Prefs.userId(this)
        val device = Prefs.deviceId(this)
        val app = UpiApps.forCheck(this)
        io.execute {
            val o = api.precheck(user, l.payee, l.name, amount, channel, app, device, l.note)
            runOnUiThread { if (!isFinishing) render(o, payment = true) }
        }
    }

    private fun onContinue() {
        val l = link ?: return finish()
        risk?.let { record(if (it.alert) "paid_anyway" else "paid") }   // the payment then enters the live history
        val view = Intent(Intent.ACTION_VIEW, l.uri)
        @Suppress("DEPRECATION")
        val apps = packageManager.queryIntentActivities(view, 0).filter { it.activityInfo.packageName != packageName }
        when (apps.size) {
            0 -> Toast.makeText(this, R.string.no_upi_app, Toast.LENGTH_LONG).show()
            1 -> forward(view, apps[0].activityInfo.packageName)
            else -> {
                val labels = apps.map { it.loadLabel(packageManager).toString() }.toTypedArray()
                AlertDialog.Builder(this)
                    .setTitle(R.string.choose_app)
                    .setItems(labels) { _, i -> forward(view, apps[i].activityInfo.packageName) }
                    .show()
            }
        }
    }

    /** Explicit package, so the link does not come back to this app (guide 7.2 a). */
    private fun forward(view: Intent, pkg: String) {
        UpiApps.nameOf(pkg)?.let { Prefs.setLastApp(this, it) }   // sent as `app` with the next check
        startActivity(Intent(view).setPackage(pkg))
        finish()
    }

    // ---------------- SMS ----------------
    private fun checkSms(text: String) {
        setTitle(R.string.sms_check)
        title.setText(R.string.sms_check)
        sub.text = text.take(160)
        btnContinue.visibility = View.GONE
        btnCancel.setText(R.string.close)
        payee = TextScan.vpa(text)
        val user = Prefs.userId(this)
        io.execute {
            val o = api.analyzeSms(text, null, user)
            runOnUiThread { if (!isFinishing) render(o, payment = false) }
        }
    }

    /** Opened from a background warning: the answer is already here. */
    private fun showStored(json: String, source: String) {
        val r = Risk.parse(JSONObject(json))
        val parsed = JSONObject(json).optJSONObject("parsed")
        payee = parsed?.optString("vpa")?.takeIf { it.contains("@") }
        val heading = if (source == "collect") R.string.collect_check else R.string.sms_check
        setTitle(heading)
        title.setText(heading)
        val amount = parsed?.optDouble("amount")?.takeIf { !it.isNaN() && it > 0 }
        sub.text = listOfNotNull(payee, amount?.let { money(it) }).joinToString(" · ")
        btnContinue.visibility = View.GONE
        btnCancel.setText(R.string.close)
        render(Outcome.Ok(r), payment = false)
    }

    // ---------------- result ----------------
    private fun render(o: Outcome, payment: Boolean) {
        progress.visibility = View.GONE
        progressText.visibility = View.GONE
        btnReport.visibility = if (payee != null) View.VISIBLE else View.GONE
        when (o) {
            is Outcome.Unverified -> {
                unverified.visibility = View.VISIBLE
                unverified.text = getString(R.string.unverified, o.why)
                if (payment) btnContinue.setText(R.string.continue_anyway)
            }
            is Outcome.Ok -> showRisk(o.risk, payment)
        }
    }

    private fun showRisk(r: Risk, payment: Boolean) {
        risk = r
        val color = ContextCompat.getColor(this, Risks.color(r.severity))
        card.visibility = View.VISIBLE
        card.strokeColor = color
        headline.setTextColor(color)
        headline.setText(Risks.headline(r.band, r.severity))
        val type = r.categoryName?.let { "$it (${r.categoryCode})" }
        scoreLine.text = listOfNotNull(
            getString(R.string.score_line, r.band, String.format(Locale.US, "%.2f", r.score)), type,
        ).joinToString(" · ")
        reasons.text = if (r.reasons.isEmpty() || !r.alert) getString(R.string.no_reasons)
        else r.reasons.joinToString("\n") { "• $it" }
        val tips = if (Prefs.hindi(this) && r.adviceHi.isNotEmpty()) r.adviceHi else r.adviceEn
        advice.text = if (tips.isEmpty()) getString(if (r.alert) R.string.generic_advice else R.string.low_advice)
        else tips.joinToString("\n") { "• $it" }
        reports.visibility = if (r.reports > 0) View.VISIBLE else View.GONE
        reports.text = resources.getQuantityString(R.plurals.reports, r.reports, r.reports)
        if (payment) {
            btnContinue.setText(if (r.band == "High") R.string.pay_anyway else R.string.continue_pay)
            btnCancel.setText(if (r.alert) R.string.dont_pay else R.string.cancel)
        }
    }

    private fun onReport() {
        val vpa = payee ?: return
        val user = Prefs.userId(this)
        io.execute {
            val ok = api.reportVpa(vpa, user, "reported from the app")
            risk?.let { api.action(it.predId, "reported") }
            runOnUiThread {
                Toast.makeText(this, if (ok) R.string.reported else R.string.report_failed, Toast.LENGTH_SHORT).show()
                if (ok) btnReport.isEnabled = false
            }
        }
    }

    private fun record(action: String) {
        val id = risk?.predId ?: return
        val a = api
        Thread { a.action(id, action) }.start()
    }

    private fun money(a: Double) = "₹" + String.format(Locale("en", "IN"), "%,.2f", a)

    private fun channelLabel(ch: String) = when (ch) {
        "qr" -> R.string.ch_qr
        "collect" -> R.string.ch_collect
        "manual" -> R.string.ch_manual
        else -> R.string.ch_link
    }
}
