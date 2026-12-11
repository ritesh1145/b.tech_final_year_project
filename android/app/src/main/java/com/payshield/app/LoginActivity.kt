package com.payshield.app

import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.util.concurrent.Executors

/** Sign in or create an account on the PayShield server. The token is kept in Prefs and sent with every check. */
class LoginActivity : AppCompatActivity() {
    private val io = Executors.newSingleThreadExecutor()
    private var registering = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_login)
        val server = findViewById<EditText>(R.id.server)
        val name = findViewById<EditText>(R.id.name)
        val email = findViewById<EditText>(R.id.email)
        val password = findViewById<EditText>(R.id.password)
        val password2 = findViewById<EditText>(R.id.password2)
        val upiUser = findViewById<EditText>(R.id.upiUser)
        val rule = findViewById<TextView>(R.id.rule)
        val error = findViewById<TextView>(R.id.error)
        val title = findViewById<TextView>(R.id.title)
        val go = findViewById<Button>(R.id.btnGo)
        val switch = findViewById<Button>(R.id.btnSwitch)
        server.setText(Prefs.server(this))
        email.setText(Prefs.email(this))
        upiUser.setText(Prefs.userId(this))

        fun mode() {
            val v = if (registering) View.VISIBLE else View.GONE
            listOf(name, password2, upiUser, rule).forEach { it.visibility = v }
            val label = getString(if (registering) R.string.create_account else R.string.sign_in)
            title.text = label
            go.text = label
            switch.setText(if (registering) R.string.to_sign_in else R.string.to_register)
            error.visibility = View.GONE
        }
        switch.setOnClickListener { registering = !registering; mode() }

        go.setOnClickListener {
            val base = server.text.toString().trim().trimEnd('/')
            val mail = email.text.toString().trim()
            val pw = password.text.toString()
            if (registering && pw != password2.text.toString()) {
                error.text = getString(R.string.pw_mismatch); error.visibility = View.VISIBLE; return@setOnClickListener
            }
            go.isEnabled = false
            go.text = getString(R.string.signing_in)
            val reg = registering
            val nm = name.text.toString().trim()
            val uu = upiUser.text.toString().trim()
            io.execute {
                val r = runCatching {
                    val api = Api(base)
                    if (reg) api.register(mail, pw, nm, uu, Prefs.deviceId(this)) else api.signIn(mail, pw)
                }
                runOnUiThread {
                    go.isEnabled = true
                    mode()
                    r.onSuccess { j ->
                        val u = j.getJSONObject("user")
                        Prefs.signIn(this, base, j.getString("token"), u.optString("email"), u.optString("name"),
                            u.optString("role", "user"), u.optString("upi_user_id"))
                        startActivity(Intent(this, MainActivity::class.java))
                        finish()
                    }.onFailure { e ->
                        error.text = e.message ?: getString(R.string.offline, base)
                        error.visibility = View.VISIBLE
                    }
                }
            }
        }
        mode()
    }

    override fun onDestroy() {
        io.shutdown()
        super.onDestroy()
    }
}
