package io.github.taehunkim.ondolsaem.engine

import android.content.Context
import android.os.Build
import android.util.Log
import com.google.mediapipe.tasks.decision.DecisionMaker
import com.google.mediapipe.tasks.decision.DecisionMakerDelegate
import com.google.mediapipe.tasks.decision.DecisionMakerOptions
import io.github.taehunkim.ondolsaem.sdk.DecisionAnswer
import io.github.taehunkim.ondolsaem.sdk.DecisionQuestion
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Single-pass decisions with MediaPipe Decision Maker (`com.google.mediapipe:tasks-decision`) on a `.litertlm` file
 * another model already downloaded: Gemma 4 (the chat model; reads the text with an LLM, calibrated, slow) or
 * EmbeddingGemma 2 (the embedding model; compares embeddings, fast, probabilities not calibrated). See
 * docs/decision-eval.md. Each question set is prewarmed once ([CACHE] most recently used); the text is cut to
 * [maxChars] so it fits [maxTokens].
 *
 * The emulator on Apple M4 hosts must boot with `arm64.nosme arm64.nosve` (scripts/emu-start.sh), or the native
 * library dies with SIGILL on an SVE instruction.
 */
class MediaPipeDecider(
    override val modelId: String,
    context: Context,
    model: File,
    maxTokens: Int,
    private val maxChars: Int,
) : Decider {
    private val dm: DecisionMaker = create(context, model, maxTokens)
    /** Question sets already prewarmed (their JSON), the [CACHE] most recently used. */
    private val prewarmed = object : LinkedHashMap<String, Unit>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Unit>?) = size > CACHE
    }

    @Synchronized
    override fun entail(premise: String, hypotheses: List<String>): FloatArray {
        if (hypotheses.isEmpty()) return FloatArray(0)
        val answers = decide(premise, hypotheses.withIndex().associate { (i, h) -> "h$i" to DecisionQuestion.Bool(h) })
        return FloatArray(hypotheses.size) { (answers.getValue("h$it") as DecisionAnswer.Bool).probability }
    }

    /**
     * All questions in one `evaluateJson` call: the text is read once where the model allows (EmbeddingGemma embeds it
     * once; Gemma 4 was about 40 % faster than one call per question on the emulator). Yes/no and score answers equal
     * the per-question calls; choice probabilities differ by a few hundredths (docs/decision-eval.md).
     */
    @Synchronized
    override fun decide(state: String, questions: Map<String, DecisionQuestion>): Map<String, DecisionAnswer> {
        val keys = questions.keys.toList()
        val qs = MediaPipeJson.questions(keys.indices.associate { "q$it" to questions.getValue(keys[it]) })
        val questionsJson = qs.toString()
        if (prewarmed.put(questionsJson, Unit) == null) dm.prewarmJson(JSONObject().put("state", "").put("questions", qs).toString())
        val out = dm.evaluateJson(JSONObject().put("state", state.take(maxChars)).put("questions", qs).toString())
        val results = MediaPipeJson.answers(out, keys.indices.associate { "q$it" to questions.getValue(keys[it]) })
        return keys.indices.associate { keys[it] to results.getValue("q$it") }
    }

    override fun close() = dm.close()

    companion object {
        private const val TAG = "MediaPipeDecider"
        private const val CACHE = 64

        /** GPU where there is one; the CPU when the GPU cannot take the model (and always on the emulator). */
        private fun create(context: Context, model: File, maxTokens: Int): DecisionMaker {
            fun with(d: DecisionMakerDelegate) = DecisionMaker.createFromOptions(
                context, DecisionMakerOptions.builder().setModelPath(model.absolutePath).setMaxNumTokens(maxTokens).setDelegate(d).build(),
            )
            val emulator = Build.HARDWARE.contains("ranchu") || Build.HARDWARE.contains("goldfish")
            if (!emulator) {
                try { return with(DecisionMakerDelegate.GPU) } catch (e: Exception) { Log.w(TAG, "GPU failed for ${model.name}, using the CPU", e) }
            }
            return with(DecisionMakerDelegate.CPU)
        }
    }
}

/**
 * Decision Maker's JSON (`evaluateJson`): questions as `noul` (yes/no), `choice` (`criteria`: key → description) and
 * `score` (`rubric`: levels; a `levels` field is ignored and gives five default levels), answers under `results`.
 */
internal object MediaPipeJson {
    fun questions(questions: Map<String, DecisionQuestion>): JSONObject {
        val qs = JSONObject()
        for ((key, q) in questions) qs.put(key, when (q) {
            is DecisionQuestion.Bool -> JSONObject().put("type", "noul").put("condition", q.condition)
            // an empty description would leave an embedding model nothing to compare: use the key
            is DecisionQuestion.Choice -> JSONObject().put("type", "choice").put("instructions", q.instructions)
                .put("criteria", JSONObject().also { c -> q.options.forEach { (k, d) -> c.put(k, d.ifBlank { k }) } })
            is DecisionQuestion.Score -> JSONObject().put("type", "score").put("instructions", q.instructions).put("rubric", JSONArray(q.levels))
        })
        return qs
    }

    fun answers(json: String, questions: Map<String, DecisionQuestion>): Map<String, DecisionAnswer> {
        val results = JSONObject(json).getJSONObject("results")
        return questions.mapValues { (key, q) ->
            val r = results.getJSONObject(key)
            val confidence = r.getDouble("confidence").toFloat()
            when (q) {
                is DecisionQuestion.Bool -> DecisionAnswer.Bool(r.getDouble("probability").toFloat(), confidence)
                is DecisionQuestion.Choice -> {
                    val p = r.getJSONObject("probabilities")
                    val probs = q.options.keys.associateWith { p.optDouble(it, 0.0).toFloat() }
                    DecisionAnswer.Choice(r.optString("selected_key").takeIf { it in probs } ?: probs.maxBy { it.value }.key, probs, confidence)
                }
                is DecisionQuestion.Score -> {
                    val p = r.getJSONArray("probabilities").let { a -> (0 until a.length()).map { a.getDouble(it).toFloat() } }
                    DecisionAnswer.Score(r.getDouble("expected_score").toFloat(), p, p.indices.maxBy { p[it] }, confidence)
                }
            }
        }
    }
}
