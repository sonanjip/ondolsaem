package io.github.taehunkim.ondolsaem.sdk

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.ln

/** One question of a [DecisionRequest] (API 6). */
sealed interface DecisionQuestion {
    /** Is [condition] true of the state? A statement reads best ("The note mentions a payment."). */
    data class Bool(val condition: String) : DecisionQuestion

    /** Which one of [options] (key → description; the description may be empty) fits the state best. */
    data class Choice(val options: Map<String, String>, val instructions: String = "") : DecisionQuestion

    /** Where the state sits on an ordered rubric, [levels] from lowest to highest. */
    data class Score(val levels: List<String>, val instructions: String = "") : DecisionQuestion
}

/** The answer to one [DecisionQuestion]; [confidence] is 0 when every answer is equally likely, 1 when one is certain. */
sealed interface DecisionAnswer {
    val confidence: Float

    data class Bool(val probability: Float, override val confidence: Float) : DecisionAnswer {
        val value: Boolean get() = probability >= 0.5f
    }

    /** [probabilities] over the option keys (sum 1). */
    data class Choice(val selected: String, val probabilities: Map<String, Float>, override val confidence: Float) : DecisionAnswer

    /** [expected]: the expected level index (0 = lowest), [probabilities] per level, [mostLikely] the likeliest index. */
    data class Score(val expected: Float, val probabilities: List<Float>, val mostLikely: Int, override val confidence: Float) : DecisionAnswer
}

/**
 * Several questions about one text ([state]), answered in one call ([OndolSaemClient.decide], API 6). Ask everything
 * about a text in one request: the host reads it once where the model allows. Build with [decisionRequest].
 */
data class DecisionRequest(val state: String, val questions: Map<String, DecisionQuestion>) {
    /** Throws [IllegalArgumentException] when the request breaks a limit (see [DecisionRequest.Companion]). */
    fun validate() {
        require(questions.isNotEmpty()) { "no questions" }
        require(questions.size <= MAX_QUESTIONS) { "at most $MAX_QUESTIONS questions per request" }
        for ((key, q) in questions) {
            require(key.isNotBlank()) { "blank question key" }
            when (q) {
                is DecisionQuestion.Bool -> require(q.condition.isNotBlank()) { "$key: blank condition" }
                is DecisionQuestion.Choice -> {
                    require(q.options.size in MIN_OPTIONS..MAX_OPTIONS) { "$key: $MIN_OPTIONS to $MAX_OPTIONS options" }
                    require(q.options.keys.none { it.isBlank() }) { "$key: blank option key" }
                }
                is DecisionQuestion.Score -> {
                    require(q.levels.size in MIN_LEVELS..MAX_LEVELS) { "$key: $MIN_LEVELS to $MAX_LEVELS levels" }
                    require(q.levels.none { it.isBlank() }) { "$key: blank level" }
                }
            }
        }
    }

    /**
     * `{"state": "...", "questions": {"key": {"type": "boolean", "condition": "..."},
     * "key2": {"type": "choice", "instructions": "...", "options": {"a": "description"}},
     * "key3": {"type": "score", "instructions": "...", "levels": ["low", "high"]}}}`
     */
    fun toJson(): String {
        val qs = JSONObject()
        for ((key, q) in questions) qs.put(key, when (q) {
            is DecisionQuestion.Bool -> JSONObject().put("type", BOOLEAN).put("condition", q.condition)
            is DecisionQuestion.Choice -> JSONObject().put("type", CHOICE).put("instructions", q.instructions)
                .put("options", JSONObject().also { o -> q.options.forEach { (k, v) -> o.put(k, v) } })
            is DecisionQuestion.Score -> JSONObject().put("type", SCORE).put("instructions", q.instructions).put("levels", JSONArray(q.levels))
        })
        return JSONObject().put("state", state).put("questions", qs).toString()
    }

    companion object {
        const val MAX_QUESTIONS = 16
        const val MIN_OPTIONS = 2
        const val MAX_OPTIONS = 26
        const val MIN_LEVELS = 2
        const val MAX_LEVELS = 10
        private const val BOOLEAN = "boolean"
        private const val CHOICE = "choice"
        private const val SCORE = "score"

        /** Parses [toJson]'s format (question and option order is kept on Android, whose org.json keeps insertion order); throws [IllegalArgumentException] when malformed. */
        fun fromJson(json: String): DecisionRequest = try {
            val o = JSONObject(json)
            val qs = o.getJSONObject("questions")
            val questions = LinkedHashMap<String, DecisionQuestion>()
            for (key in qs.keys()) {
                val q = qs.getJSONObject(key)
                questions[key] = when (val type = q.getString("type")) {
                    BOOLEAN -> DecisionQuestion.Bool(q.getString("condition"))
                    CHOICE -> q.getJSONObject("options").let { opts ->
                        DecisionQuestion.Choice(opts.keys().asSequence().associateWith { opts.getString(it) }, q.optString("instructions"))
                    }
                    SCORE -> q.getJSONArray("levels").let { arr ->
                        DecisionQuestion.Score((0 until arr.length()).map { arr.getString(it) }, q.optString("instructions"))
                    }
                    else -> throw IllegalArgumentException("$key: unknown question type $type")
                }
            }
            DecisionRequest(o.optString("state"), questions)
        } catch (e: org.json.JSONException) {
            throw IllegalArgumentException("malformed decision request: ${e.message}", e)
        }

        /** `{"key": {"type": "boolean", "probability": p, "confidence": c}, "k2": {"type": "choice", "selected": ...}}` */
        fun answersToJson(answers: Map<String, DecisionAnswer>): String {
            val o = JSONObject()
            for ((key, a) in answers) o.put(key, when (a) {
                is DecisionAnswer.Bool -> JSONObject().put("type", BOOLEAN).put("probability", a.probability.toDouble())
                is DecisionAnswer.Choice -> JSONObject().put("type", CHOICE).put("selected", a.selected)
                    .put("probabilities", JSONObject().also { p -> a.probabilities.forEach { (k, v) -> p.put(k, v.toDouble()) } })
                is DecisionAnswer.Score -> JSONObject().put("type", SCORE).put("expected", a.expected.toDouble())
                    .put("probabilities", JSONArray(a.probabilities.map { it.toDouble() })).put("most_likely", a.mostLikely)
            }.put("confidence", a.confidence.toDouble()))
            return o.toString()
        }

        fun answersFromJson(json: String): Map<String, DecisionAnswer> {
            val o = JSONObject(json)
            val out = LinkedHashMap<String, DecisionAnswer>()
            for (key in o.keys()) {
                val a = o.getJSONObject(key)
                val c = a.getDouble("confidence").toFloat()
                out[key] = when (val type = a.getString("type")) {
                    BOOLEAN -> DecisionAnswer.Bool(a.getDouble("probability").toFloat(), c)
                    CHOICE -> a.getJSONObject("probabilities").let { p ->
                        DecisionAnswer.Choice(a.getString("selected"), p.keys().asSequence().associateWith { p.getDouble(it).toFloat() }, c)
                    }
                    SCORE -> a.getJSONArray("probabilities").let { p ->
                        DecisionAnswer.Score(a.getDouble("expected").toFloat(), (0 until p.length()).map { p.getDouble(it).toFloat() }, a.getInt("most_likely"), c)
                    }
                    else -> throw IllegalArgumentException("$key: unknown answer type $type")
                }
            }
            return out
        }

        /** Confidence of a distribution: 1 − normalized entropy (0 = uniform, 1 = one certain answer). */
        fun confidence(probabilities: Collection<Float>): Float {
            if (probabilities.size < 2) return 1f
            val h = probabilities.filter { it > 0f }.sumOf { -it * ln(it.toDouble()) }
            return (1.0 - h / ln(probabilities.size.toDouble())).coerceIn(0.0, 1.0).toFloat()
        }
    }
}

/** `decisionRequest(text) { boolean("paid", "…"); choice("topic") { option("work", "…") }; score("urgency", listOf(…)) }` */
fun decisionRequest(state: String, build: DecisionRequestBuilder.() -> Unit): DecisionRequest =
    DecisionRequestBuilder().apply(build).let { DecisionRequest(state, it.questions) }

class DecisionRequestBuilder internal constructor() {
    internal val questions = LinkedHashMap<String, DecisionQuestion>()

    fun boolean(key: String, condition: String) { questions[key] = DecisionQuestion.Bool(condition) }

    fun choice(key: String, instructions: String = "", options: ChoiceBuilder.() -> Unit) {
        questions[key] = DecisionQuestion.Choice(ChoiceBuilder().apply(options).options, instructions)
    }

    fun score(key: String, levels: List<String>, instructions: String = "") { questions[key] = DecisionQuestion.Score(levels, instructions) }

    class ChoiceBuilder internal constructor() {
        internal val options = LinkedHashMap<String, String>()
        fun option(key: String, description: String = "") { options[key] = description }
    }
}
