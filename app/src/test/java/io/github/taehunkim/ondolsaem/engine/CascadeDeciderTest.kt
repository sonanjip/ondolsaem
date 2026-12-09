package io.github.taehunkim.ondolsaem.engine

import io.github.taehunkim.ondolsaem.sdk.DecisionAnswer
import io.github.taehunkim.ondolsaem.sdk.DecisionQuestion
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CascadeDeciderTest {
    /** Answers each hypothesis with its table value; records what it was asked. */
    private class Table(private val p: Map<String, Float>, private val fail: Boolean = false) : Decider {
        override val modelId = "t"
        val asked = mutableListOf<List<String>>()
        var closed = false
        override fun entail(premise: String, hypotheses: List<String>): FloatArray {
            asked += hypotheses
            if (fail) error("broken")
            return FloatArray(hypotheses.size) { p.getValue(hypotheses[it]) }
        }
        override fun close() { closed = true }
    }

    @Test fun onlyUnsureYesNoGoToTheSecondModelInOneCall() {
        val first = Table(mapOf("a" to 0.9f, "b" to 0.5f, "c" to 0.1f, "d" to 0.31f))
        val second = Table(mapOf("b" to 0.95f, "d" to 0.02f))
        val d = CascadeDecider("x", first) { second }
        assertArrayEquals(floatArrayOf(0.9f, 0.95f, 0.1f, 0.02f), d.entail("text", listOf("a", "b", "c", "d")), 0f)
        assertEquals(listOf(listOf("b", "d")), second.asked)
    }

    @Test fun theSecondModelIsNotLoadedWhenTheFirstIsSure() {
        var loads = 0
        val d = CascadeDecider("x", Table(mapOf("a" to 0.95f, "b" to 0.05f))) { loads++; Table(emptyMap()) }
        d.entail("text", listOf("a", "b"))
        assertEquals(0, loads)
    }

    @Test fun firstAnswersStandWhenTheSecondFailsOrDoesNotLoad() {
        val broken = CascadeDecider("x", Table(mapOf("a" to 0.5f))) { Table(emptyMap(), fail = true) }
        assertArrayEquals(floatArrayOf(0.5f), broken.entail("t", listOf("a")), 0f)
        var loads = 0
        val missing = CascadeDecider("x", Table(mapOf("a" to 0.5f))) { loads++; error("not installed") }
        assertArrayEquals(floatArrayOf(0.5f), missing.entail("t", listOf("a")), 0f)
        missing.entail("t", listOf("a"))
        assertEquals("a load that failed is not retried", 1, loads)
    }

    @Test fun decideSendsOnlyUnsureQuestions() {
        // EntailAnswers turns options into statements "<key>: <description>"; the table answers them
        val first = Table(mapOf("tag" to 0.6f, "sure" to 0.95f).withDefault { 0.5f })
        val second = Table(emptyMap<String, Float>().withDefault { 0.8f })
        val d = CascadeDecider("x", first) { second }
        val a = d.decide("text", mapOf("q1" to DecisionQuestion.Bool("tag"), "q2" to DecisionQuestion.Bool("sure")))
        assertEquals(0.8f, (a.getValue("q1") as DecisionAnswer.Bool).probability, 0f)
        assertEquals(0.95f, (a.getValue("q2") as DecisionAnswer.Bool).probability, 0f)
        assertEquals(listOf(listOf("tag")), second.asked)
    }

    @Test fun unsureChoiceAndScore() {
        assertTrue(CascadeDecider.unsure(DecisionAnswer.Choice("a", mapOf("a" to 0.6f, "b" to 0.4f), 0.03f)))
        assertTrue(!CascadeDecider.unsure(DecisionAnswer.Choice("a", mapOf("a" to 0.95f, "b" to 0.05f), 0.7f)))
        assertTrue(CascadeDecider.unsure(DecisionAnswer.Score(1f, listOf(0.2f, 0.5f, 0.3f), 1, 0.1f)))
    }

    @Test fun closesBoth() {
        val first = Table(mapOf("a" to 0.5f)); val second = Table(mapOf("a" to 0.9f))
        val d = CascadeDecider("x", first) { second }
        d.entail("t", listOf("a")); d.close()
        assertTrue(first.closed && second.closed)
    }
}
