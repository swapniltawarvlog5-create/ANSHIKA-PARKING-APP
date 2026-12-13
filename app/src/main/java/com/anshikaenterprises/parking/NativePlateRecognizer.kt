package com.anshikaenterprises.parking

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Paint
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Base64
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Native Android plate recognizer:
 * 1. PRIMARY (when online & API key configured): Gemini 2.5 Flash Vision API
 *    (`gemini-2.5-flash`, `thinkingBudget: 0`, `temperature: 0`).
 * 2. FALLBACK (when offline, no key, or API error): On-device Google ML Kit Text Recognition
 *    with multi-pass contrast/crop preprocessing + [IndianPlateParser].
 */
object NativePlateRecognizer {

    private val recognizer: TextRecognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    data class RecognitionOutput(
        val plate: String,
        val rawText: String,
        val source: String
    )

    fun isNetworkAvailable(context: Context): Boolean {
        return try {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                ?: return false
            val network = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(network) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        } catch (_: Exception) {
            false
        }
    }

    fun recognizeFromDataUrl(
        context: Context,
        dataUrl: String,
        geminiApiKey: String = "",
        parkedPlates: List<String> = emptyList()
    ): RecognitionOutput {
        val original = decodeBase64Bitmap(dataUrl)
            ?: return RecognitionOutput("", "", "none")

        val rawLogs = mutableListOf<String>()
        var bestResult = IndianPlateParser.ParseResult("", 0, "")

        try {
            // 1. PRIMARY: Gemini 2.5 Flash Vision API when internet is available and key is set
            val cleanGeminiKey = geminiApiKey.trim()
            if (cleanGeminiKey.isNotEmpty() && isNetworkAvailable(context)) {
                val geminiRes = recognizeWithGeminiVision(original, cleanGeminiKey, parkedPlates)
                if (geminiRes.plate.isNotEmpty()) {
                    return geminiRes
                }
            }

            // 2. FALLBACK: Multi-pass on-device Google ML Kit + IndianPlateParser
            // Pass 1: Full image (upscaled if small for crisp bike plate characters)
            val pass1Bmp = ensureReasonableSize(original, minLongSide = 1100, maxLongSide = 1800)
            val pass1Res = runMlKitPass(pass1Bmp, parkedPlates)
            if (pass1Bmp !== original) pass1Bmp.recycle()
            if (pass1Res.rawText.isNotBlank()) rawLogs.add(pass1Res.rawText)
            if (pass1Res.score > bestResult.score) bestResult = pass1Res

            // Pass 2: Center crop (78% x 68%) + contrast boost (strips background/shop signage)
            if (bestResult.score < 85) {
                val crop2 = cropRelative(original, 0.11f, 0.16f, 0.78f, 0.68f)
                val enhanced2 = applyColorBoost(crop2, grayscale = false, contrast = 1.45f, brightness = -12f)
                crop2.recycle()
                val scaled2 = ensureReasonableSize(enhanced2, minLongSide = 1000, maxLongSide = 1600)
                if (scaled2 !== enhanced2) enhanced2.recycle()
                val pass2Res = runMlKitPass(scaled2, parkedPlates)
                scaled2.recycle()
                if (pass2Res.rawText.isNotBlank()) rawLogs.add(pass2Res.rawText)
                if (pass2Res.score > bestResult.score) bestResult = pass2Res
            }

            // Pass 3: Tighter center band (70% x 50%) + high-contrast grayscale (handles fancy fonts & yellow plates)
            if (bestResult.score < 85) {
                val crop3 = cropRelative(original, 0.15f, 0.24f, 0.70f, 0.50f)
                val enhanced3 = applyColorBoost(crop3, grayscale = true, contrast = 1.85f, brightness = -20f)
                crop3.recycle()
                val scaled3 = ensureReasonableSize(enhanced3, minLongSide = 1000, maxLongSide = 1500)
                if (scaled3 !== enhanced3) enhanced3.recycle()
                val pass3Res = runMlKitPass(scaled3, parkedPlates)
                scaled3.recycle()
                if (pass3Res.rawText.isNotBlank()) rawLogs.add(pass3Res.rawText)
                if (pass3Res.score > bestResult.score) bestResult = pass3Res
            }

            // Combined raw text check if individual passes returned fragments
            if (bestResult.plate.isEmpty() && rawLogs.isNotEmpty()) {
                val combined = rawLogs.joinToString("\n")
                val parsedCombined = IndianPlateParser.parseFromRawText(combined, parkedPlates)
                if (parsedCombined.isNotEmpty()) {
                    bestResult = IndianPlateParser.ParseResult(parsedCombined, 55, combined)
                }
            }

            if (bestResult.plate.isNotEmpty()) {
                return RecognitionOutput(
                    plate = bestResult.plate,
                    rawText = bestResult.rawText,
                    source = "mlkit"
                )
            }

            return RecognitionOutput("", rawLogs.firstOrNull() ?: "", "none")
        } finally {
            if (!original.isRecycled) {
                original.recycle()
            }
        }
    }

    private fun runMlKitPass(bitmap: Bitmap, parkedPlates: List<String>): IndianPlateParser.ParseResult {
        val image = InputImage.fromBitmap(bitmap, 0)
        val latch = CountDownLatch(1)
        var visionText: Text? = null

        recognizer.process(image)
            .addOnSuccessListener { result ->
                visionText = result
                latch.countDown()
            }
            .addOnFailureListener {
                latch.countDown()
            }

        latch.await(6, TimeUnit.SECONDS)
        val vt = visionText ?: return IndianPlateParser.ParseResult("", 0, "")
        return IndianPlateParser.parseFromVisionText(vt, bitmap.width, bitmap.height, parkedPlates)
    }

    private fun recognizeWithGeminiVision(
        bitmap: Bitmap,
        apiKey: String,
        parkedPlates: List<String>
    ): RecognitionOutput {
        val resized = capMaxSize(bitmap, 1024)
        val jpegBytes = ByteArrayOutputStream().use { baos ->
            resized.compress(Bitmap.CompressFormat.JPEG, 85, baos)
            baos.toByteArray()
        }
        if (resized !== bitmap) resized.recycle()

        val base64Jpeg = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)
        var conn: HttpURLConnection? = null
        try {
            val url = URL("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent")
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 6000
                readTimeout = 10000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("x-goog-api-key", apiKey)
            }

            val prompt = "Read ONLY the Indian vehicle registration number plate from this image. " +
                "Ignore 'IND', vertical laser serials, dealer/shop/brand names, and phone numbers. " +
                "Combine 2-line bike plates into one uppercase line (e.g., 'MH 27 CF 8859', 'MH 27 AG 5946'). " +
                "Standard Indian state plates have ONLY 1 or 2 series letters after the 2-digit district code (never 3 letters, except BH series like '22 BH 1234 AA'). " +
                "Do not mistake a mounting bolt or slash between characters for a letter. " +
                "Reply with ONLY the plate number or NONE."

            val payload = JSONObject().apply {
                put("contents", JSONArray().put(JSONObject().apply {
                    put("parts", JSONArray()
                        .put(JSONObject().put("text", prompt))
                        .put(JSONObject().put("inline_data", JSONObject().apply {
                            put("mime_type", "image/jpeg")
                            put("data", base64Jpeg)
                        }))
                    )
                }))
                put("generationConfig", JSONObject().apply {
                    put("temperature", 0.0)
                    put("maxOutputTokens", 32)
                    put("thinkingConfig", JSONObject().apply {
                        put("thinkingBudget", 0)
                    })
                })
            }

            conn.outputStream.use { os ->
                os.write(payload.toString().toByteArray(Charsets.UTF_8))
            }

            val code = conn.responseCode
            if (code in 200..299) {
                val body = conn.inputStream.bufferedReader().use { it.readText() }
                val json = JSONObject(body)
                val text = json.optJSONArray("candidates")
                    ?.optJSONObject(0)
                    ?.optJSONObject("content")
                    ?.optJSONArray("parts")
                    ?.optJSONObject(0)
                    ?.optString("text", "")
                    ?.trim()
                    ?: ""

                if (text.isNotEmpty() && !text.equals("NONE", ignoreCase = true)) {
                    val parsed = IndianPlateParser.parseFromRawText(text, parkedPlates)
                    if (parsed.isNotEmpty()) {
                        return RecognitionOutput(parsed, text, "gemini")
                    }
                }
            }
        } catch (_: Exception) {
            // Network/API error - caller falls back to ML Kit
        } finally {
            conn?.disconnect()
        }
        return RecognitionOutput("", "", "none")
    }

    private fun decodeBase64Bitmap(dataUrl: String): Bitmap? {
        return try {
            val commaIdx = dataUrl.indexOf(',')
            val pureBase64 = if (commaIdx >= 0) dataUrl.substring(commaIdx + 1) else dataUrl
            val bytes = Base64.decode(pureBase64, Base64.DEFAULT)
            val opts = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
        } catch (_: Exception) {
            null
        }
    }

    private fun ensureReasonableSize(src: Bitmap, minLongSide: Int, maxLongSide: Int): Bitmap {
        val w = src.width
        val h = src.height
        val longSide = max(w, h)
        if (longSide in minLongSide..maxLongSide) return src

        val scale = if (longSide < minLongSide) {
            minLongSide.toFloat() / longSide.toFloat()
        } else {
            maxLongSide.toFloat() / longSide.toFloat()
        }
        val nw = max(1, (w * scale).roundToInt())
        val nh = max(1, (h * scale).roundToInt())
        return Bitmap.createScaledBitmap(src, nw, nh, true)
    }

    private fun capMaxSize(src: Bitmap, maxLongSide: Int): Bitmap {
        val w = src.width
        val h = src.height
        val longSide = max(w, h)
        if (longSide <= maxLongSide) return src
        val scale = maxLongSide.toFloat() / longSide.toFloat()
        return Bitmap.createScaledBitmap(
            src,
            max(1, (w * scale).roundToInt()),
            max(1, (h * scale).roundToInt()),
            true
        )
    }

    private fun cropRelative(src: Bitmap, rx: Float, ry: Float, rw: Float, rh: Float): Bitmap {
        val x = (src.width * rx).roundToInt().coerceIn(0, src.width - 1)
        val y = (src.height * ry).roundToInt().coerceIn(0, src.height - 1)
        val w = (src.width * rw).roundToInt().coerceIn(1, src.width - x)
        val h = (src.height * rh).roundToInt().coerceIn(1, src.height - y)
        return Bitmap.createBitmap(src, x, y, w, h)
    }

    private fun applyColorBoost(
        src: Bitmap,
        grayscale: Boolean,
        contrast: Float,
        brightness: Float
    ): Bitmap {
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val cm = ColorMatrix()

        if (grayscale) {
            val sat = ColorMatrix().apply { setSaturation(0f) }
            cm.postConcat(sat)
        }

        val shift = (-0.5f * contrast + 0.5f) * 255f + brightness
        val contrastMatrix = ColorMatrix(
            floatArrayOf(
                contrast, 0f, 0f, 0f, shift,
                0f, contrast, 0f, 0f, shift,
                0f, 0f, contrast, 0f, shift,
                0f, 0f, 0f, 1f, 0f
            )
        )
        cm.postConcat(contrastMatrix)
        paint.colorFilter = ColorMatrixColorFilter(cm)
        canvas.drawBitmap(src, 0f, 0f, paint)
        return out
    }
}
