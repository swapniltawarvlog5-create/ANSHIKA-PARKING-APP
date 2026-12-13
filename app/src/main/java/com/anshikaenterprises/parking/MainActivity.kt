package com.anshikaenterprises.parking

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.webkit.JavascriptInterface
import android.webkit.PermissionRequest
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    companion object {
        // Optional: paste your Google Gemini API key here to bundle it in the APK,
        // or set it directly inside the app's Cloud/Settings modal (saved in SharedPreferences/localStorage).
        private const val DEFAULT_GEMINI_API_KEY = ""
        private const val PREFS_NAME = "anshika_parking_prefs"
        private const val KEY_GEMINI_API = "gemini_api_key"
    }

    private lateinit var webView: WebView
    private var fileUploadCallback: ValueCallback<Array<Uri>>? = null
    private var cameraPhotoUri: Uri? = null
    private val ocrExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    private val fileChooserLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val callback = fileUploadCallback ?: return@registerForActivityResult
        var results: Array<Uri>? = null
        if (result.resultCode == Activity.RESULT_OK) {
            val dataUri = result.data?.data
            if (dataUri != null) {
                results = arrayOf(dataUri)
            } else if (cameraPhotoUri != null) {
                results = arrayOf(cameraPhotoUri!!)
            }
        }
        callback.onReceiveValue(results)
        fileUploadCallback = null
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        @Suppress("DEPRECATION")
        cameraPhotoUri = savedInstanceState?.getParcelable("camera_photo_uri")

        requestCameraPermissionIfNeeded()

        webView = findViewById(R.id.webView)
        val settings: WebSettings = webView.settings
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        settings.databaseEnabled = true
        settings.allowFileAccess = true
        settings.allowContentAccess = true
        settings.mediaPlaybackRequiresUserGesture = false
        settings.mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW

        webView.addJavascriptInterface(AndroidOcrBridge(), "AndroidOcr")
        webView.webViewClient = WebViewClient()
        webView.webChromeClient = object : WebChromeClient() {
            override fun onPermissionRequest(request: PermissionRequest?) {
                request?.let { runOnUiThread { it.grant(it.resources) } }
            }

            override fun onShowFileChooser(
                webView: WebView?,
                filePathCallback: ValueCallback<Array<Uri>>?,
                fileChooserParams: FileChooserParams?
            ): Boolean {
                fileUploadCallback?.onReceiveValue(null)
                fileUploadCallback = filePathCallback

                val takePictureIntent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
                cameraPhotoUri = createTempPhotoUri()
                cameraPhotoUri?.let { uri ->
                    takePictureIntent.putExtra(MediaStore.EXTRA_OUTPUT, uri)
                    takePictureIntent.addFlags(
                        Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                    )
                }

                if (fileChooserParams?.isCaptureEnabled == true &&
                    takePictureIntent.resolveActivity(packageManager) != null
                ) {
                    fileChooserLauncher.launch(takePictureIntent)
                    return true
                }

                val contentSelectionIntent = Intent(Intent.ACTION_GET_CONTENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "image/*"
                }

                val chooserIntent = Intent(Intent.ACTION_CHOOSER).apply {
                    putExtra(Intent.EXTRA_INTENT, contentSelectionIntent)
                    putExtra(Intent.EXTRA_TITLE, "Take Vehicle Photo or Choose Image")
                    putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(takePictureIntent))
                }
                fileChooserLauncher.launch(chooserIntent)
                return true
            }
        }

        webView.loadUrl("file:///android_asset/index.html")

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (webView.canGoBack()) webView.goBack() else finish()
            }
        })
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putParcelable("camera_photo_uri", cameraPhotoUri)
    }

    override fun onDestroy() {
        super.onDestroy()
        ocrExecutor.shutdownNow()
    }

    private fun requestCameraPermissionIfNeeded() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 101)
        }
    }

    private fun createTempPhotoUri(): Uri? {
        return try {
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())
            val photoFile = File.createTempFile("VEHICLE_${stamp}_", ".jpg", cacheDir)
            FileProvider.getUriForFile(this, "$packageName.fileprovider", photoFile)
        } catch (_: Exception) {
            null
        }
    }

    private inner class AndroidOcrBridge {

        @JavascriptInterface
        fun isAvailable(): Boolean = true

        @JavascriptInterface
        fun setGeminiApiKey(key: String?) {
            val clean = (key ?: "").trim()
            getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_GEMINI_API, clean)
                .apply()
        }

        @JavascriptInterface
        fun getGeminiApiKey(): String {
            val saved = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getString(KEY_GEMINI_API, "")
                ?.trim()
                ?: ""
            return saved.ifEmpty { DEFAULT_GEMINI_API_KEY.trim() }
        }

        @JavascriptInterface
        fun recognizePlate(
            callbackId: String,
            photoDataUrl: String,
            geminiApiKey: String?,
            parkedPlatesJson: String?
        ) {
            val jsKey = (geminiApiKey ?: "").trim()
            if (jsKey.isNotEmpty()) {
                setGeminiApiKey(jsKey)
            }
            val effectiveKey = jsKey.ifEmpty { getGeminiApiKey() }
            val parkedList = parseParkedPlatesJson(parkedPlatesJson)
            ocrExecutor.execute {
                val result = try {
                    NativePlateRecognizer.recognizeFromDataUrl(
                        context = this@MainActivity,
                        dataUrl = photoDataUrl,
                        geminiApiKey = effectiveKey,
                        parkedPlates = parkedList
                    )
                } catch (_: Exception) {
                    NativePlateRecognizer.RecognitionOutput("", "", "none")
                }

                val payloadJson = JSONObject().apply {
                    put("plate", result.plate)
                    put("rawText", result.rawText)
                    put("source", result.source)
                }.toString()

                val safeCb = JSONObject.quote(callbackId)
                val safePayload = JSONObject.quote(payloadJson)

                runOnUiThread {
                    if (!isDestroyed && !isFinishing) {
                        webView.evaluateJavascript(
                            "window.__onNativeOcrResult && window.__onNativeOcrResult($safeCb, $safePayload);",
                            null
                        )
                    }
                }
            }
        }

        @JavascriptInterface
        fun parseIndianPlate(rawText: String?, parkedPlatesJson: String?): String {
            if (rawText.isNullOrBlank()) return ""
            return IndianPlateParser.parseFromRawText(rawText, parseParkedPlatesJson(parkedPlatesJson))
        }

        private fun parseParkedPlatesJson(jsonStr: String?): List<String> {
            if (jsonStr.isNullOrBlank()) return emptyList()
            return try {
                val arr = JSONArray(jsonStr)
                List(arr.length()) { idx -> arr.optString(idx, "") }.filter { it.isNotBlank() }
            } catch (_: Exception) {
                emptyList()
            }
        }
    }
}
