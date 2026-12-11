package com.payshield.app

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.os.Bundle
import android.view.View
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity

/** The web dashboard (Analyze, Live alerts, History, Review, Graph, Trends) served by the backend at the
 *  server address from Settings. The backend serves it after `npm run build` in frontend/. */
class DashboardActivity : AppCompatActivity() {
    private lateinit var web: WebView
    private lateinit var error: View

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_dashboard)
        title = getString(R.string.dashboard)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        val server = Prefs.server(this)
        web = findViewById(R.id.web)
        error = findViewById(R.id.error)
        val progress = findViewById<ProgressBar>(R.id.progress)
        findViewById<TextView>(R.id.errorText).text = getString(R.string.dashboard_offline, server)
        findViewById<Button>(R.id.btnRetry).setOnClickListener {
            error.visibility = View.GONE
            web.visibility = View.VISIBLE
            web.reload()
        }

        web.settings.javaScriptEnabled = true          // the dashboard is a React app
        web.settings.domStorageEnabled = true
        web.webViewClient = object : WebViewClient() {
            override fun onPageStarted(view: WebView, url: String?, favicon: Bitmap?) {
                progress.visibility = View.VISIBLE
            }

            override fun onPageFinished(view: WebView, url: String?) {
                progress.visibility = View.GONE
            }

            override fun onReceivedError(view: WebView, req: WebResourceRequest, err: WebResourceError) {
                if (req.isForMainFrame) {
                    progress.visibility = View.GONE
                    web.visibility = View.GONE
                    error.visibility = View.VISIBLE
                }
            }

            // stay inside the app only for the dashboard's own pages
            override fun shouldOverrideUrlLoading(view: WebView, req: WebResourceRequest): Boolean =
                !req.url.toString().startsWith(server)
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (web.canGoBack()) web.goBack() else finish()
            }
        })
        // the token goes in the #fragment (never sent to the server or logged); the dashboard keeps it and removes it
        val start = Prefs.token(this)?.let { "$server/#token=$it" } ?: "$server/"
        if (savedInstanceState == null) web.loadUrl(start) else web.restoreState(savedInstanceState)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        web.saveState(outState)
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    override fun onDestroy() {
        web.destroy()
        super.onDestroy()
    }
}
