package io.github.taehunkim.ondolsaem.engine

import android.util.Log
import io.github.taehunkim.ondolsaem.sdk.DecisionAnswer
import io.github.taehunkim.ondolsaem.sdk.DecisionQuestion

/**
 * Asks [first] (fast) every question and [second] (slow, loaded at its first use) only the ones [first] is unsure
 * about ([unsure]), all of a request in one call. When [second] cannot load or answer, [first]'s answers stand.
 *
 * Bench (docs/decision-eval.md): EmbeddingGemma 2 first and Gemma 4 E2B second sends about a fifth of the yes/no
 * questions to Gemma and is about as accurate as Gemma alone.
 */
class CascadeDecider(
    override val modelId: String,
    private val first: Decider,
    private val loadSecond: () -> Decider,
) : Decider {
    private var second: Decider? = null
    private var secondFailed = false

    @Synchronized private fun second(): Decider? {
        if (second == null && !secondFailed) {
            second = runCatching(loadSecond).onFailure { secondFailed = true; Log.w(TAG, "$modelId: second model did not load", it) }.getOrNull()
        }
        return second
    }

    override fun entail(premise: String, hypotheses: List<String>): FloatArray {
        val p = first.entail(premise, hypotheses)
        val redo = hypotheses.indices.filter { unsureYes(p[it]) }
        if (redo.isEmpty()) return p
        val q = ask { it.entail(premise, redo.map(hypotheses::get)) } ?: return p
        redo.forEachIndexed { j, i -> p[i] = q[j] }
        return p
    }

    override fun entailImage(imageBytes: ByteArray, premise: String, hypotheses: List<String>): FloatArray =
        first.entailImage(imageBytes, premise, hypotheses)

    override fun decide(state: String, questions: Map<String, DecisionQuestion>): Map<String, DecisionAnswer> {
        val a = first.decide(state, questions)
        val redo = questions.filterKeys { k -> a[k]?.let(::unsure) ?: true }
        if (redo.isEmpty()) return a
        val b = ask { it.decide(state, redo) } ?: return a
        return a + b.filterKeys { it in redo }
    }

    private fun <T> ask(block: (Decider) -> T): T? {
        val d = second() ?: return null
        return runCatching { block(d) }.onFailure { Log.w(TAG, "$modelId: second model failed, keeping the first answers", it) }.getOrNull()
    }

    override fun close() {
        first.close()
        synchronized(this) { second?.close(); second = null }
    }

    companion object {
        private const val TAG = "OndolSaem.Cascade"
        /** EmbeddingGemma's yes/no between these is unreliable: true tags reach 0.12-0.71, false ones up to 0.51. */
        const val YES_LOW = 0.30f
        const val YES_HIGH = 0.70f
        /** A choice or score whose likeliest answer is below this goes to the second model. */
        const val SURE = 0.90f

        fun unsureYes(p: Float) = p >= YES_LOW && p < YES_HIGH

        fun unsure(a: DecisionAnswer): Boolean = when (a) {
            is DecisionAnswer.Bool -> unsureYes(a.probability)
            is DecisionAnswer.Choice -> (a.probabilities.values.maxOrNull() ?: 0f) < SURE
            is DecisionAnswer.Score -> (a.probabilities.maxOrNull() ?: 0f) < SURE
        }
    }
}
