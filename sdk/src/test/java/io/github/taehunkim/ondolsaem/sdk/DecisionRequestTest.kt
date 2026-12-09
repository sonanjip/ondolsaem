package io.github.taehunkim.ondolsaem.sdk

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class DecisionRequestTest {
    private val request = decisionRequest("스타벅스 아메리카노 4,500원 카드 결제") {
        boolean("paid", "이 글은 결제 내역이다.")
        choice("topic", "가장 알맞은 주제") { option("receipt", "영수증·결제"); option("travel", "여행"); option("none") }
        score("urgency", listOf("낮음", "보통", "높음"))
    }

    @Test fun jsonRoundTrips() {
        val back = DecisionRequest.fromJson(request.toJson())
        assertEquals(request.state, back.state)
        assertEquals(request.questions.keys, back.questions.keys)
        assertEquals(request.questions.getValue("paid"), back.questions.getValue("paid"))
        assertEquals(request.questions.getValue("urgency"), back.questions.getValue("urgency"))
        val choice = back.questions.getValue("topic") as DecisionQuestion.Choice
        assertEquals(mapOf("receipt" to "영수증·결제", "travel" to "여행", "none" to ""), choice.options)
        assertEquals("가장 알맞은 주제", choice.instructions)
    }

    @Test fun answersRoundTrip() {
        val answers = mapOf(
            "paid" to DecisionAnswer.Bool(0.9f, 0.8f),
            "topic" to DecisionAnswer.Choice("receipt", mapOf("receipt" to 0.75f, "travel" to 0.25f), 0.19f),
            "urgency" to DecisionAnswer.Score(0.5f, listOf(0.6f, 0.3f, 0.1f), 0, 0.27f),
        )
        assertEquals(answers, DecisionRequest.answersFromJson(DecisionRequest.answersToJson(answers)))
        assertTrue((answers.getValue("paid") as DecisionAnswer.Bool).value)
    }

    @Test fun limitsAreChecked() {
        request.validate()
        assertThrows(IllegalArgumentException::class.java) { DecisionRequest("x", emptyMap()).validate() }
        assertThrows(IllegalArgumentException::class.java) {
            decisionRequest("x") { choice("one") { option("only") } }.validate()
        }
        assertThrows(IllegalArgumentException::class.java) {
            decisionRequest("x") { score("s", (1..11).map { "$it" }) }.validate()
        }
        assertThrows(IllegalArgumentException::class.java) {
            decisionRequest("x") { repeat(DecisionRequest.MAX_QUESTIONS + 1) { boolean("q$it", "c") } }.validate()
        }
        assertThrows(IllegalArgumentException::class.java) { DecisionRequest.fromJson("""{"questions":{"q":{"type":"rank"}}}""") }
        assertThrows(IllegalArgumentException::class.java) { DecisionRequest.fromJson("not json") }
    }

    @Test fun confidenceIsOneMinusNormalizedEntropy() {
        assertEquals(0f, DecisionRequest.confidence(listOf(0.25f, 0.25f, 0.25f, 0.25f)), 1e-6f)
        assertEquals(1f, DecisionRequest.confidence(listOf(1f, 0f, 0f)), 1e-6f)
        val c = DecisionRequest.confidence(listOf(0.9f, 0.1f))
        assertTrue(c in 0.5f..0.6f)
    }
}
