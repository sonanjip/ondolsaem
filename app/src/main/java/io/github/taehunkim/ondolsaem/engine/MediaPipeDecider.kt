package io.github.taehunkim.ondolsaem.engine

import android.content.Context
import android.os.Build
import android.util.Log
import com.google.mediapipe.tasks.decision.BooleanQuestion
import com.google.mediapipe.tasks.decision.ChoiceQuestion
import com.google.mediapipe.tasks.decision.DecisionMaker
import com.google.mediapipe.tasks.decision.DecisionMakerDelegate
import com.google.mediapipe.tasks.decision.DecisionMakerOptions
import com.google.mediapipe.tasks.decision.ScoreQuestion
import io.github.taehunkim.ondolsaem.sdk.DecisionAnswer
import io.github.taehunkim.ondolsaem.sdk.DecisionQuestion
import java.io.File

/**
 * Single-pass decisions with MediaPipe Decision Maker (`com.google.mediapipe:tasks-decision`) on a `.litertlm` file
 * another model already downloaded: Gemma 4 (the chat model; reads the text with an LLM, calibrated, slow) or
 * EmbeddingGemma 2 (the embedding model; compares embeddings, fast, probabilities not calibrated). See
 * docs/decision-eval.md. Questions are prewarmed once and kept ([CACHE] most recently used); the text is cut to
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
    private val cache = object : LinkedHashMap<Any, Any>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Any, Any>?) = size > CACHE
    }

    @Synchronized
    override fun entail(premise: String, hypotheses: List<String>): FloatArray {
        val text = premise.take(maxChars)
        return FloatArray(hypotheses.size) { dm.evaluate(text, bool(hypotheses[it])).probabilityTrue }
    }

    @Synchronized
    override fun decide(state: String, questions: Map<String, DecisionQuestion>): Map<String, DecisionAnswer> {
        val text = state.take(maxChars)
        return questions.mapValues { (_, q) ->
            when (q) {
                is DecisionQuestion.Bool -> dm.evaluate(text, bool(q.condition)).let { DecisionAnswer.Bool(it.probabilityTrue, it.confidence) }
                is DecisionQuestion.Choice -> dm.evaluate(text, choice(q)).let { r ->
                    DecisionAnswer.Choice(r.selectedKey, q.options.keys.associateWith { r.probabilities[it] ?: 0f }, r.confidence)
                }
                is DecisionQuestion.Score -> dm.evaluate(text, score(q)).let { r ->
                    val p = r.probabilities.toList()
                    DecisionAnswer.Score(r.expectedScore, p, p.indices.maxBy { p[it] }, r.confidence)
                }
            }
        }
    }

    private fun bool(condition: String): BooleanQuestion =
        cache.getOrPut(condition) { BooleanQuestion(condition).also { dm.prewarm(it) } } as BooleanQuestion

    private fun choice(q: DecisionQuestion.Choice): ChoiceQuestion = cache.getOrPut(q) {
        // an empty description would leave an embedding model nothing to compare: use the key
        val criteria = q.options.mapValues { (key, description) -> description.ifBlank { key } }
        ChoiceQuestion(criteria = criteria, instructions = q.instructions).also { dm.prewarm(it) }
    } as ChoiceQuestion

    private fun score(q: DecisionQuestion.Score): ScoreQuestion =
        cache.getOrPut(q) { ScoreQuestion(rubric = q.levels, instructions = q.instructions) } as ScoreQuestion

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
