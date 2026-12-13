package com.anshikaenterprises.parking

import android.graphics.Rect
import com.google.mlkit.vision.text.Text
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Smart Indian RTO Vehicle Number Plate Parser.
 *
 * Rules enforced:
 * - Standard Indian state RTO plates have ONLY 1 or 2 series letters after district digits
 *   (e.g., MH 27 CF 8859, MH 27 AG 5946), NEVER 3 letters.
 * - Bharat (BH) series plates follow YY BH NNNN LL (e.g., 22 BH 1234 AA).
 * - Filters out tiny text (< 35% of main plate height), vertical text on the left ("IND" /
 *   laser serial like "AA..."), mounting bolts/slashes, dealer shop names, and phone numbers.
 */
object IndianPlateParser {

    private val INDIAN_STATES = setOf(
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TN", "TG", "TR", "TS", "UK", "UA", "UP", "WB"
    )

    private val STATE_TYPO_MAP = mapOf(
        "WH" to "MH", "NH" to "MH", "AH" to "MH", "HH" to "MH",
        "M4" to "MH", "M1" to "MH", "MI" to "MH", "H4" to "MH",
        "6J" to "GJ", "CJ" to "GJ", "G1" to "GJ",
        "K4" to "KA", "D1" to "DL", "0L" to "DL", "OL" to "DL",
        "0D" to "OD", "8R" to "BR", "R1" to "RJ", "T1" to "TN",
        "5K" to "SK", "U8" to "UP"
    )

    private val NOISE_WORDS = setOf(
        "IND", "1ND", "LND", "IHD", "IN0", "ND", "INDIA", "BHARAT",
        "HONDA", "HUMDA", "HURDA", "HAAN", "HERO", "BAJAJ", "TVS", "SUZUKI",
        "YAMAHA", "ACTIVA", "ROYAL", "ENFIELD", "MARUTI", "TATA", "HYUNDAI",
        "MAHINDRA", "KIA", "TOYOTA", "MG", "SKODA", "VOLKSWAGEN", "RENAULT",
        "NISSAN", "FORD", "CHEVROLET", "JEEP", "EICHER", "ASHOK", "LEYLAND",
        "AMRAVATI", "PUNE", "MUMBAI", "NAGPUR", "NASHIK", "THANE", "DELHI",
        "ANSHIKA", "ENTERPRISES", "MOTORS", "MOTOR", "AUTOMOBILES", "AUTOMOBILE",
        "AUTO", "AGENCY", "AGENCIES", "SHOWROOM", "DEALER", "DEALERS",
        "SALES", "SERVICE", "SPARES", "AUTHORISED", "AUTHORIZED", "WHEELS",
        "ACCESS", "JUPITER", "SPLENDOR", "PULSAR", "SHINE", "PLATINA",
        "PASSION", "UNICORN", "CLASSIC", "DIO", "SCOOTY", "DESTINI",
        "APACHE", "DISCOVER", "GLAMOUR", "BULLET", "THAR", "SWIFT",
        "BALENO", "CRETA", "INNOVA", "ERTIGA", "WAGONR", "ALTO", "NEXON",
        "PUNCH", "FORTUNER", "SCORPIO", "BOLERO", "DZIRE", "BREZZA",
        "PH", "TEL", "MOB", "MOBILE", "CELL", "CALL", "CONTACT",
        "GOVT", "GOVERNMENT", "MAHARASHTRA", "POLICE", "PRESS", "PARKING",
        "STAND", "PVT", "LTD", "LIMITED", "SHREE", "SHRI", "NEW", "SAI"
    )

    private data class PatternSpec(
        val sLen: Int,
        val dLen: Int,
        val lLen: Int,
        val nLen: Int,
        val baseScore: Int
    )

    // Standard Indian state plates ONLY allow 1 or 2 series letters (never 3).
    private val PLATE_PATTERNS = listOf(
        PatternSpec(2, 2, 2, 4, 100), // Most common: MH 27 CF 8859, MH 27 AG 5946
        PatternSpec(2, 2, 1, 4, 95),  // Single series: MH 27 C 8859
        PatternSpec(2, 1, 2, 4, 84),  // 1-digit district: DL 4 CA 1234
        PatternSpec(2, 2, 2, 3, 72),  // 3-digit number: MH 27 CF 885
        PatternSpec(2, 2, 1, 3, 66)   // 1-letter + 3-digit: MH 27 C 885
    )

    private data class OcrLine(
        val rawText: String,
        val compact: String,
        val box: Rect?,
        val height: Int,
        val centerX: Float,
        val centerY: Float
    )

    data class ParseResult(
        val plate: String,
        val score: Int,
        val rawText: String
    )

    fun toLetterChar(ch: Char): Char = when (ch) {
        '0' -> 'O'
        '1' -> 'I'
        '2' -> 'Z'
        '3' -> 'B'
        '4' -> 'A'
        '5' -> 'S'
        '6' -> 'G'
        '7' -> 'T'
        '8' -> 'B'
        '9' -> 'Q'
        else -> ch
    }

    fun toDigitChar(ch: Char): Char = when (ch) {
        'O', 'Q', 'D', 'C', 'U' -> '0'
        'I', 'L', 'T', 'J' -> '1'
        'Z' -> '2'
        'E' -> '3'
        'A' -> '4'
        'S' -> '5'
        'G' -> '6'
        'Y' -> '7'
        'B' -> '8'
        else -> ch
    }

    private fun isVerticalBox(box: Rect?, text: String): Boolean {
        if (box == null) return false
        val trimmed = text.trim()
        if (trimmed.length >= 2 && box.height() > box.width() * 1.35f) return true
        return false
    }

    private fun isLeftVerticalNoise(text: String, box: Rect?, plateMinLeft: Int, mainHeight: Int): Boolean {
        val compact = text.uppercase().replace(Regex("[^A-Z0-9]"), "")
        if (compact.isEmpty()) return true
        if (compact in setOf("IND", "1ND", "LND", "IHD", "IN0", "ND", "ID")) return true
        // HSRP laser-etched serial number on the left (e.g. AA1023456789)
        if (Regex("""^AA\d{4,}$""").matches(compact)) return true
        if (box != null && mainHeight > 0) {
            if (isVerticalBox(box, text)) return true
            // Narrow text sitting strictly to the left of the main plate characters
            val onFarLeft = box.left < plateMinLeft - (mainHeight * 0.15f) &&
                box.right <= plateMinLeft + (mainHeight * 0.20f)
            if (onFarLeft && ((compact.length <= 3 && !compact.any { it.isDigit() }) || Regex("""^[A-Z]{1,2}\d{5,}$""").matches(compact))) {
                return true
            }
        }
        return false
    }

    private fun cleanLineText(raw: String): String {
        val upper = raw.uppercase()
        // Remove Indian phone numbers / landlines and HSRP laser serials
        val noNoise = upper
            .replace(Regex("""\+91[\s\-]?\d{5}[\s\-]?\d{5}"""), " ")
            .replace(Regex("""\b\d{5}[\s\-]\d{5}\b"""), " ")
            .replace(Regex("""\b0\d{2,4}[\s\-]\d{6,8}\b"""), " ")
            .replace(Regex("""\bAA\d{5,}\b"""), " ")

        val tokens = noNoise.split(Regex("""[^A-Z0-9]+"""))
            .filter { it.isNotEmpty() }
            .filter { tok ->
                if (tok in NOISE_WORDS) return@filter false
                // Filter out 7+ digit standalone numbers (phone/chassis/serial)
                if (tok.length >= 7 && tok.all { it.isDigit() }) return@filter false
                // Filter out HSRP laser serials like AA10293847
                if (Regex("""^AA\d{4,}$""").matches(tok)) return@filter false
                true
            }
        var joined = tokens.joinToString("")
        // Strip attached IND or laser AA prefix/suffix
        joined = joined.replace(Regex("""^(?:IND|1ND|LND|IHD|ND)(?=[A-Z]{2}\d)"""), "")
        joined = joined.replace(Regex("""(?:IND|1ND)$"""), "")
        return joined
    }

    /**
     * Parses a Google ML Kit [Text] object using bounding-box height filtering (< 35% discarded),
     * left-side vertical "IND"/laser-serial filtering, and multi-line stitching.
     */
    fun parseFromVisionText(
        visionText: Text,
        imageWidth: Int,
        imageHeight: Int,
        parkedPlates: List<String> = emptyList()
    ): ParseResult {
        val parkedSet = parkedPlates
            .map { it.uppercase().replace(Regex("[^A-Z0-9]"), "") }
            .filter { it.isNotEmpty() }
            .toSet()

        // First collect raw lines to establish main plate text height & left boundary
        val rawLines = mutableListOf<Pair<Text.Line, Int>>() // line to blockIndex
        visionText.textBlocks.forEachIndexed { bIdx, block ->
            for (line in block.lines) {
                rawLines.add(line to bIdx)
            }
        }
        if (rawLines.isEmpty()) return ParseResult("", 0, visionText.text)

        val horizontalHeights = rawLines.mapNotNull { (line, _) ->
            val b = line.boundingBox
            if (b != null && !isVerticalBox(b, line.text)) b.height() else null
        }
        val mainPlateHeight = (horizontalHeights.maxOrNull()
            ?: rawLines.mapNotNull { it.first.boundingBox?.height() }.maxOrNull()
            ?: 0).coerceAtLeast(1)

        // Estimate plate left edge from lines that are at least 50% of main plate height
        val prominentLefts = rawLines.mapNotNull { (line, _) ->
            val b = line.boundingBox
            val clean = cleanLineText(line.text)
            if (b != null && b.height() >= mainPlateHeight * 0.50f && !isVerticalBox(b, line.text) && clean.length >= 2) {
                b.left
            } else null
        }
        val plateMinLeft = prominentLefts.minOrNull() ?: 0

        val allLines = mutableListOf<OcrLine>()
        val blocksLinesMap = linkedMapOf<Int, MutableList<OcrLine>>()

        for ((line, bIdx) in rawLines) {
            val lineBox = line.boundingBox
            val lineH = lineBox?.height() ?: 0

            // 1. Filter out tiny text (< 35% of main plate text height)
            if (lineBox != null && lineH < mainPlateHeight * 0.35f) continue

            // 2. Filter out vertical text on the left ("IND" / laser serial)
            if (isLeftVerticalNoise(line.text, lineBox, plateMinLeft, mainPlateHeight)) continue

            val filteredText = if (line.elements.isNotEmpty() && lineH > 0) {
                line.elements.filter { el ->
                    val eb = el.boundingBox
                    val txt = el.text.trim()
                    val upperTxt = txt.uppercase()
                    if (upperTxt in setOf("IND", "1ND", "LND", "IHD", "IN0", "ND")) return@filter false
                    if (Regex("""^AA\d{3,}$""").matches(upperTxt)) return@filter false
                    if (eb != null && isVerticalBox(eb, txt)) return@filter false
                    // Filter tiny elements (< 42% of line height) such as mounting bolts/rivets/slashes
                    if (eb != null && eb.height() < lineH * 0.42f) return@filter false
                    // Filter isolated 1-char rivet/bolt artifacts shorter than 62% of line height
                    if (eb != null && txt.length == 1 && eb.height() < lineH * 0.62f) return@filter false
                    true
                }.joinToString(" ") { it.text }
            } else {
                line.text
            }

            val compact = cleanLineText(filteredText)
            val minLen = if (lineH >= mainPlateHeight * 0.55f) 1 else 2
            if (compact.length < minLen) continue

            val ocrLine = OcrLine(
                rawText = line.text,
                compact = compact,
                box = lineBox,
                height = lineH,
                centerX = lineBox?.exactCenterX() ?: (imageWidth / 2f),
                centerY = lineBox?.exactCenterY() ?: (imageHeight / 2f)
            )
            allLines.add(ocrLine)
            blocksLinesMap.getOrPut(bIdx) { mutableListOf() }.add(ocrLine)
        }

        val candidates = mutableListOf<Pair<String, Int>>()

        fun lineBonus(lines: List<OcrLine>): Int {
            val avgH = lines.map { it.height }.average().toFloat()
            val heightBonus = if (avgH >= mainPlateHeight * 0.65f) 10 else if (avgH >= mainPlateHeight * 0.4f) 4 else -6
            val avgCx = lines.map { it.centerX }.average().toFloat()
            val avgCy = lines.map { it.centerY }.average().toFloat()
            val dx = abs(avgCx - imageWidth / 2f) / max(1f, imageWidth / 2f)
            val dy = abs(avgCy - imageHeight / 2f) / max(1f, imageHeight / 2f)
            val centerBonus = if (dx < 0.45f && dy < 0.45f) 6 else 0
            return heightBonus + centerBonus
        }

        // 1. Single-line candidates
        for (line in allLines) {
            collectMatches(line.compact, baseBonus = lineBonus(listOf(line)) + 6, parkedSet, candidates)
        }

        // 2. Intra-block consecutive 2-line and 3-line candidates
        for (bLines in blocksLinesMap.values) {
            for (i in 0 until bLines.size - 1) {
                val l1 = bLines[i]
                val l2 = bLines[i + 1]
                collectPairMatches(l1.compact, l2.compact, lineBonus(listOf(l1, l2)) + 4, parkedSet, candidates)
                if (i + 2 < bLines.size) {
                    val l3 = bLines[i + 2]
                    collectMatches(
                        l1.compact + l2.compact + l3.compact,
                        baseBonus = lineBonus(listOf(l1, l2, l3)),
                        parkedSet,
                        candidates
                    )
                }
            }
        }

        // 3. Spatial cross-block 2-line and 3-line bike plate stitching
        val sortedLines = allLines.sortedBy { it.centerY }
        for (i in sortedLines.indices) {
            val top = sortedLines[i]
            for (j in i + 1 until sortedLines.size) {
                val bot = sortedLines[j]
                if (!areLinesSpatiallyPairable(top, bot, imageHeight)) continue
                collectPairMatches(top.compact, bot.compact, lineBonus(listOf(top, bot)) + 2, parkedSet, candidates)

                val stitchedLen = top.compact.length + bot.compact.length
                if (stitchedLen in 4..7) {
                    for (k in j + 1 until sortedLines.size) {
                        val third = sortedLines[k]
                        if (areLinesSpatiallyPairable(bot, third, imageHeight)) {
                            collectMatches(
                                top.compact + bot.compact + third.compact,
                                baseBonus = lineBonus(listOf(top, bot, third)),
                                parkedSet,
                                candidates
                            )
                        }
                    }
                }
            }
        }

        // 4. Full joined text fallback
        if (sortedLines.isNotEmpty()) {
            val fullCompact = sortedLines.joinToString("") { it.compact }
            collectMatches(fullCompact, baseBonus = -5, parkedSet, candidates)
        }

        val best = candidates.maxByOrNull { it.second }
        if (best != null && best.second >= 45) {
            return ParseResult(best.first, best.second, visionText.text)
        }

        // 5. Fallback: unique 4-digit match against currently parked vehicles (for OUT matching)
        if (parkedPlates.isNotEmpty()) {
            val uniqueHit = findUniqueParkedFourDigitMatch(visionText.text, parkedPlates)
            if (uniqueHit.isNotEmpty()) {
                return ParseResult(uniqueHit, 40, visionText.text)
            }
        }

        return ParseResult("", 0, visionText.text)
    }

    /**
     * Parses raw text (e.g. from Gemini Vision or multi-line OCR string).
     */
    fun parseFromRawText(rawText: String, parkedPlates: List<String> = emptyList()): String {
        if (rawText.isBlank()) return ""
        val parkedSet = parkedPlates
            .map { it.uppercase().replace(Regex("[^A-Z0-9]"), "") }
            .filter { it.isNotEmpty() }
            .toSet()

        val cleanedLines = rawText.split(Regex("[\r\n]+"))
            .map { cleanLineText(it) }
            .filter { it.isNotEmpty() }

        val candidates = mutableListOf<Pair<String, Int>>()
        for (line in cleanedLines) {
            collectMatches(line, baseBonus = 8, parkedSet, candidates)
        }
        for (i in cleanedLines.indices) {
            for (j in i + 1 until cleanedLines.size) {
                collectPairMatches(cleanedLines[i], cleanedLines[j], baseBonus = 4, parkedSet, candidates)
                if (j + 1 < cleanedLines.size) {
                    collectMatches(
                        cleanedLines[i] + cleanedLines[j] + cleanedLines[j + 1],
                        baseBonus = 0,
                        parkedSet,
                        candidates
                    )
                }
            }
        }
        val full = cleanedLines.joinToString("")
        collectMatches(full, baseBonus = -4, parkedSet, candidates)

        val best = candidates.maxByOrNull { it.second }
        if (best != null && best.second >= 45) return best.first

        if (parkedPlates.isNotEmpty()) {
            return findUniqueParkedFourDigitMatch(rawText, parkedPlates)
        }
        return ""
    }

    /**
     * Joins [top] and [bot] cleanly, and also recovers from a stray mounting-bolt / slash
     * misread as a single boundary character (e.g., "MH27C" + "TF8859" -> "MH 27 CF 8859").
     */
    private fun collectPairMatches(
        top: String,
        bot: String,
        baseBonus: Int,
        parkedSet: Set<String>,
        out: MutableList<Pair<String, Int>>
    ) {
        val direct = top + bot
        val beforeCount = out.size
        collectMatches(direct, baseBonus, parkedSet, out)

        // Only try boundary bolt-char stripping if exact join did not already produce a clean hit
        val hadCleanHit = out.subList(beforeCount, out.size).any { it.second >= 80 }
        if (!hadCleanHit && direct.length >= 10) {
            // Stray bolt at start of bottom line (e.g., "TF8859" or "1F8859" or "IF8859")
            if (bot.length >= 5 && bot[0] in setOf('T', 'I', 'L', '1', '0', 'O')) {
                collectMatches(top + bot.substring(1), baseBonus - 18, parkedSet, out)
            }
            // Stray bolt at end of top line (e.g., "MH27CT" + "F8859")
            if (top.length >= 5 && top.last() in setOf('T', 'I', 'L', '1', '0', 'O')) {
                collectMatches(top.dropLast(1) + bot, baseBonus - 18, parkedSet, out)
            }
        }
    }

    private fun areLinesSpatiallyPairable(top: OcrLine, bot: OcrLine, imageHeight: Int): Boolean {
        if (bot.centerY <= top.centerY) return false
        val tb = top.box
        val bb = bot.box
        if (tb == null || bb == null) return true
        val maxH = max(tb.height(), bb.height()).coerceAtLeast(1)
        val minH = min(tb.height(), bb.height())
        if (minH < maxH * 0.35f) return false
        val vGap = bb.top - tb.bottom
        if (vGap > max(maxH * 4.5f, imageHeight * 0.35f)) return false
        val maxW = max(tb.width(), bb.width()).coerceAtLeast(1)
        val dx = abs(top.centerX - bot.centerX)
        return dx <= maxW * 1.4f + 120f
    }

    private fun collectMatches(
        compact: String,
        baseBonus: Int,
        parkedSet: Set<String>,
        out: MutableList<Pair<String, Int>>
    ) {
        if (compact.length < 7) return

        // 1. Bharat series ONLY: YY BH NNNN LL (e.g. 22 BH 1234 AA)
        for (i in 0..compact.length - 10) {
            val sub = compact.substring(i, i + 10)
            var changes = 0
            val y = buildString {
                for (k in 0..1) {
                    val d = toDigitChar(sub[k])
                    if (d != sub[k]) changes++
                    append(d)
                }
            }
            val bh = buildString {
                for (k in 2..3) {
                    val c = toLetterChar(sub[k])
                    if (c != sub[k]) changes++
                    append(c)
                }
            }
            val num = buildString {
                for (k in 4..7) {
                    val d = toDigitChar(sub[k])
                    if (d != sub[k]) changes++
                    append(d)
                }
            }
            val ser = buildString {
                for (k in 8..9) {
                    val c = toLetterChar(sub[k])
                    if (c != sub[k]) changes++
                    append(c)
                }
            }
            if (y.all { it.isDigit() } && bh == "BH" && num.all { it.isDigit() } && ser.all { it in 'A'..'Z' }) {
                val yr = y.toIntOrNull() ?: 0
                if (yr in 21..35) {
                    val formatted = "$y BH $num $ser"
                    val noSpace = "$y$bh$num$ser"
                    val extraPenalty = if (compact.length > 10) -6 else 0
                    val parkedBonus = if (noSpace in parkedSet) 25 else 0
                    val score = 95 + baseBonus - changes * 4 + extraPenalty + parkedBonus
                    out.add(formatted to score)
                }
            }
        }

        // 2. Standard Indian State RTO plates (1 or 2 series letters ONLY)
        for (pat in PLATE_PATTERNS) {
            val totalLen = pat.sLen + pat.dLen + pat.lLen + pat.nLen
            if (compact.length < totalLen) continue
            for (i in 0..compact.length - totalLen) {
                val sub = compact.substring(i, i + totalLen)
                var changes = 0
                var statePenalty = 0

                val rawSt = sub.substring(0, pat.sLen)
                var st = buildString {
                    for (ch in rawSt) {
                        val c = toLetterChar(ch)
                        if (c != ch) changes++
                        append(c)
                    }
                }

                if (st !in INDIAN_STATES) {
                    val repaired = STATE_TYPO_MAP[st] ?: STATE_TYPO_MAP[rawSt]
                    if (repaired != null) {
                        st = repaired
                        statePenalty = 16
                    } else {
                        continue
                    }
                }

                val distStart = pat.sLen
                val serStart = distStart + pat.dLen
                val numStart = serStart + pat.lLen

                val dist = buildString {
                    for (k in distStart until serStart) {
                        val d = toDigitChar(sub[k])
                        if (d != sub[k]) changes++
                        append(d)
                    }
                }
                if (!dist.all { it.isDigit() } || dist == "00" || dist == "0") continue

                val ser = buildString {
                    for (k in serStart until numStart) {
                        val c = toLetterChar(sub[k])
                        if (c != sub[k]) changes++
                        append(c)
                    }
                }
                if (!ser.all { it in 'A'..'Z' }) continue

                val num = buildString {
                    for (k in numStart until totalLen) {
                        val d = toDigitChar(sub[k])
                        if (d != sub[k]) changes++
                        append(d)
                    }
                }
                if (!num.all { it.isDigit() } || num == "0000" || num == "000") continue
                if (changes > 3) continue

                val formatted = "$st $dist $ser $num"
                val noSpace = "$st$dist$ser$num"
                val extraChars = compact.length - totalLen
                val extraPenalty = if (extraChars > 0) -min(12, extraChars * 3) else 0
                val parkedBonus = if (noSpace in parkedSet) 25 else 0
                val score = pat.baseScore + baseBonus - statePenalty - (changes * 4) + extraPenalty + parkedBonus
                out.add(formatted to score)
            }
        }

        // 3. Recovery if a mounting bolt/slash/vertical laser mark was injected between the 2 series letters
        // (e.g. "MH27CTF8859" from "MH27C / F8859"). Only used when no standard 1- or 2-letter plate matched cleanly.
        if (compact.length >= 11 && out.none { it.second >= 80 }) {
            for (i in 0..compact.length - 11) {
                val sub = compact.substring(i, i + 11)
                val midChar = sub[5]
                if (midChar !in setOf('T', 'I', 'L', '1', '0', 'O')) continue
                val collapsed = sub.substring(0, 5) + sub.substring(6)
                val rawSt = collapsed.substring(0, 2)
                var st = rawSt.map { toLetterChar(it) }.joinToString("")
                var statePenalty = 0
                if (st !in INDIAN_STATES) {
                    val repaired = STATE_TYPO_MAP[st] ?: STATE_TYPO_MAP[rawSt] ?: continue
                    st = repaired
                    statePenalty = 16
                }
                val rawDist = collapsed.substring(2, 4)
                val rawSer = collapsed.substring(4, 6)
                val rawNum = collapsed.substring(6, 10)
                val dist = rawDist.map { toDigitChar(it) }.joinToString("")
                val ser = rawSer.map { toLetterChar(it) }.joinToString("")
                val num = rawNum.map { toDigitChar(it) }.joinToString("")
                val changes = (0..1).count { rawSt[it] != st[it] } +
                    (0..1).count { rawDist[it] != dist[it] } +
                    (0..1).count { rawSer[it] != ser[it] } +
                    (0..3).count { rawNum[it] != num[it] }
                if (changes <= 2 &&
                    dist.all { it.isDigit() } && dist != "00" &&
                    ser.all { it in 'A'..'Z' } &&
                    num.all { it.isDigit() } && num != "0000"
                ) {
                    val formatted = "$st $dist $ser $num"
                    val noSpace = "$st$dist$ser$num"
                    val parkedBonus = if (noSpace in parkedSet) 25 else 0
                    out.add(formatted to (76 + baseBonus - statePenalty - changes * 4 + parkedBonus))
                }
            }
        }
    }

    private fun findUniqueParkedFourDigitMatch(rawText: String, parkedPlates: List<String>): String {
        val cleaned = rawText.uppercase()
            .replace(Regex("""\+91[\s\-]?\d{5}[\s\-]?\d{5}"""), " ")
            .replace(Regex("""\b\d{5}[\s\-]\d{5}\b"""), " ")
            .replace(Regex("""\b\d{7,}\b"""), " ")
            .replace(Regex("""\bAA\d{4,}\b"""), " ")
        val fourDigitTokens = Regex("""(?<!\d)\d{4}(?!\d)""").findAll(cleaned)
            .map { it.value }
            .distinct()
            .toList()

        for (d4 in fourDigitTokens) {
            val hits = parkedPlates.filter { plate ->
                plate.replace(Regex("[^0-9]"), "").endsWith(d4)
            }
            if (hits.size == 1) {
                return hits[0]
            }
        }
        return ""
    }
}
