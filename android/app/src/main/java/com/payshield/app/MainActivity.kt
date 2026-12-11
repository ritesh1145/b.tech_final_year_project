package com.payshield.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import java.util.concurrent.Executors

/** Home screen: check a payment (typed or QR), check a pasted SMS, turn on background checks, settings. */
class MainActivity : AppCompatActivity() {
    private val io = Executors.newSingleThreadExecutor()
    private lateinit var status: TextView
    private lateinit var protection: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (!Prefs.signedIn(this)) {                         // every check belongs to an account
            startActivity(Intent(this, LoginActivity::class.java))
            finish()
            return
        }
        setContentView(R.layout.activity_main)
        findViewById<TextView>(R.id.account).text = getString(
            R.string.signed_in_as, Prefs.name(this).ifBlank { Prefs.email(this) }, Prefs.role(this))
        findViewById<Button>(R.id.btnSignOut).setOnClickListener {
            val api = Api.of(this)
            io.execute { api.signOut() }
            Prefs.signOut(this)
            startActivity(Intent(this, LoginActivity::class.java))
            finish()
        }
        Notifier.ensureChannel(this)
        status = findViewById(R.id.status)
        protection = findViewById(R.id.protectionStatus)

        val payee = findViewById<EditText>(R.id.payee)
        val amount = findViewById<EditText>(R.id.amount)
        findViewById<Button>(R.id.btnCheck).setOnClickListener {
            val vpa = payee.text.toString().trim()
            val a = amount.text.toString().toDoubleOrNull()
            when {
                !vpa.contains("@") -> payee.error = getString(R.string.err_vpa)
                a == null || a <= 0 -> amount.error = getString(R.string.err_amount)
                else -> openCheck(UpiLink.build(vpa, a).uri.toString(), "manual")
            }
        }
        findViewById<Button>(R.id.btnScan).setOnClickListener { scanQr() }
        findViewById<Button>(R.id.btnDashboard).setOnClickListener {
            startActivity(Intent(this, DashboardActivity::class.java))
        }

        val sms = findViewById<EditText>(R.id.smsText)
        findViewById<Button>(R.id.btnSms).setOnClickListener {
            val t = sms.text.toString().trim()
            if (t.isEmpty()) sms.error = getString(R.string.err_sms)
            else startActivity(Intent(this, PayCheckActivity::class.java).putExtra(PayCheckActivity.EXTRA_SMS, t))
        }

        findViewById<Button>(R.id.btnSmsPerm).setOnClickListener {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECEIVE_SMS), 1)
        }
        findViewById<Button>(R.id.btnNotifAccess).setOnClickListener {
            startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS))
        }
        findViewById<Button>(R.id.btnNotifPerm).setOnClickListener {
            if (Build.VERSION.SDK_INT >= 33) {
                ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 2)
            } else refreshProtection()
        }

        val server = findViewById<EditText>(R.id.server)
        val user = findViewById<EditText>(R.id.user)
        val device = findViewById<EditText>(R.id.device)
        val hindi = findViewById<SwitchCompat>(R.id.hindi)
        server.setText(Prefs.server(this))
        user.setText(Prefs.userId(this))
        device.setText(Prefs.deviceId(this))
        hindi.isChecked = Prefs.hindi(this)
        // UPI app sent with each check (model feature a_app_*); "automatic" = last app used / only one installed / GPay
        val appChoice = findViewById<Spinner>(R.id.upiApp)
        val appOptions = listOf(getString(R.string.upi_app_auto)) + UpiApps.NAMES
        appChoice.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, appOptions)
        appChoice.setSelection(Prefs.upiApp(this)?.let { UpiApps.NAMES.indexOf(it) + 1 } ?: 0)
        findViewById<Button>(R.id.btnSave).setOnClickListener {
            val app = appChoice.selectedItemPosition.takeIf { it > 0 }?.let { UpiApps.NAMES[it - 1] }
            Prefs.save(this, server.text.toString(), user.text.toString(), device.text.toString(), hindi.isChecked, app)
            val api = Api.of(this)
            val (u, d) = Prefs.userId(this) to Prefs.deviceId(this)
            io.execute { api.updateProfile(u, d) }          // the server checks payments as this user id
            Toast.makeText(this, R.string.saved, Toast.LENGTH_SHORT).show()
            refreshStatus()
        }
    }

    override fun onResume() {
        super.onResume()
        if (!Prefs.signedIn(this)) return
        refreshStatus()
        refreshProtection()
    }

    override fun onDestroy() {
        io.shutdown()
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(code, perms, results)
        refreshProtection()
    }

    private fun openCheck(upi: String, channel: String) {
        startActivity(
            Intent(this, PayCheckActivity::class.java)
                .putExtra(PayCheckActivity.EXTRA_UPI, upi)
                .putExtra(PayCheckActivity.EXTRA_CHANNEL, channel),
        )
    }

    /** (b) QR codes: a UPI QR code holds the same upi://pay?... text as a link. */
    private fun scanQr() {
        val options = GmsBarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).build()
        GmsBarcodeScanning.getClient(this, options).startScan()
            .addOnSuccessListener { code ->
                val raw = code.rawValue
                if (UpiLink.parse(raw) != null) openCheck(raw!!, "qr")
                else Toast.makeText(this, R.string.qr_not_upi, Toast.LENGTH_LONG).show()
            }
            .addOnFailureListener { e ->
                Toast.makeText(this, getString(R.string.qr_failed, e.message ?: ""), Toast.LENGTH_LONG).show()
            }
    }

    private fun refreshStatus() {
        status.setText(R.string.connecting)
        val api = Api.of(this)
        val server = Prefs.server(this)
        io.execute {
            val h = api.health()
            runOnUiThread {
                status.text = h ?: getString(R.string.offline, server)
                status.setTextColor(ContextCompat.getColor(this, if (h != null) R.color.risk_low else R.color.risk_high))
            }
        }
    }

    private fun refreshProtection() {
        val sms = ContextCompat.checkSelfPermission(this, Manifest.permission.RECEIVE_SMS) == PackageManager.PERMISSION_GRANTED
        val listener = NotificationManagerCompat.getEnabledListenerPackages(this).contains(packageName)
        val notify = NotificationManagerCompat.from(this).areNotificationsEnabled()
        fun mark(on: Boolean) = if (on) "✓" else "✗"
        protection.text = getString(R.string.protection_status, mark(sms), mark(listener), mark(notify))
    }
}
