package io.github.taehunkim.ondolsaem.engine

import io.github.taehunkim.ondolsaem.sdk.DecisionAnswer
import io.github.taehunkim.ondolsaem.sdk.DecisionQuestion
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class EntailAnswersTest {
    @Test fun eachQuestionReadsItsOwnStatements() {
        val calls = mutableListOf<List<String>>()
        // P(yes) by statement: the receipt option and the high level are likely
        val p = mapOf(
            "pay" to 0.9f,
            "이 글은 receipt(영수증)에 관한 내용이다." to 0.6f, "이 글은 travel(여행)에 관한 내용이다." to 0.2f,
            "이 글은 낮음(긴급도)에 관한 내용이다." to 0.1f, "이 글은 높음(긴급도)에 관한 내용이다." to 0.3f,
        )
        val answers = EntailAnswers.decide(
            "text",
            linkedMapOf(
                "paid" to DecisionQuestion.Bool("pay"),
                "topic" to DecisionQuestion.Choice(linkedMapOf("receipt" to "영수증", "travel" to "여행")),
                "urgency" to DecisionQuestion.Score(listOf("낮음", "높음"), "긴급도"),
            ),
        ) { _, hs -> calls += hs; FloatArray(hs.size) { p.getValue(hs[it]) } }
        assertEquals(1, calls.size)
        val paid = answers.getValue("paid") as DecisionAnswer.Bool
        assertEquals(0.9f, paid.probability, 1e-6f)
        assertEquals(0.8f, paid.confidence, 1e-6f)
        val topic = answers.getValue("topic") as DecisionAnswer.Choice
        assertEquals("receipt", topic.selected)
        assertEquals(0.75f, topic.probabilities.getValue("receipt"), 1e-6f)
        val urgency = answers.getValue("urgency") as DecisionAnswer.Score
        assertEquals(listOf(0.25f, 0.75f), urgency.probabilities)
        assertEquals(0.75f, urgency.expected, 1e-6f)
        assertEquals(1, urgency.mostLikely)
    }

    @Test fun longRequestsGoInChunksAndHaveALimit() {
        val calls = mutableListOf<Int>()
        val qs = (0 until 20).associate { "q$it" to DecisionQuestion.Bool("c$it") }
        val answers = EntailAnswers.decide("t", qs) { _, hs -> calls += hs.size; FloatArray(hs.size) { 0.5f } }
        assertEquals(listOf(16, 4), calls)
        assertEquals(20, answers.size)
        val many = DecisionQuestion.Choice((0 until 26).associate { "o$it" to "" })
        assertThrows(IllegalArgumentException::class.java) {
            EntailAnswers.decide("t", mapOf("a" to many, "b" to many, "c" to many)) { _, hs -> FloatArray(hs.size) }
        }
    }

    @Test fun zeroProbabilitiesBecomeUniform() {
        assertEquals(listOf(0.5f, 0.5f), EntailAnswers.normalize(floatArrayOf(0f, 0f)).toList())
    }
}
