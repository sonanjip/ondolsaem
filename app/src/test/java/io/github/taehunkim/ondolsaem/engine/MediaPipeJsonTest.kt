package io.github.taehunkim.ondolsaem.engine

import io.github.taehunkim.ondolsaem.sdk.DecisionAnswer
import io.github.taehunkim.ondolsaem.sdk.DecisionQuestion
import org.junit.Assert.assertEquals
import org.junit.Test

class MediaPipeJsonTest {
    private val qs = mapOf(
        "b" to DecisionQuestion.Bool("영수증이다"),
        "c" to DecisionQuestion.Choice(linkedMapOf("지출" to "결제", "여행" to "")),
        "s" to DecisionQuestion.Score(listOf("낮음", "중간", "높음"), "금액"),
    )

    @Test fun questionsUseDecisionMakerFields() {
        val j = MediaPipeJson.questions(qs)
        assertEquals("noul", j.getJSONObject("b").getString("type"))
        assertEquals("여행", j.getJSONObject("c").getJSONObject("criteria").getString("여행")) // blank → key
        assertEquals(3, j.getJSONObject("s").getJSONArray("rubric").length()) // not "levels": ignored
    }

    @Test fun answersAreParsed() {
        // shape copied from evaluateJson on the emulator
        val out = """{"results":{
            "b":{"confidence":0.8,"is_satisfied":true,"probability":0.9,"type":"boolean","value":true},
            "c":{"choice":"지출","confidence":0.9,"probabilities":{"지출":0.97,"여행":0.03},"selected_key":"지출","type":"choice"},
            "s":{"confidence":0.4,"expected_score":1.73,"probabilities":[0.07,0.13,0.8],"score":1.73,"selected_key":"3","type":"score"}}}"""
        val a = MediaPipeJson.answers(out, qs)
        assertEquals(0.9f, (a.getValue("b") as DecisionAnswer.Bool).probability, 1e-6f)
        assertEquals("지출", (a.getValue("c") as DecisionAnswer.Choice).selected)
        val s = a.getValue("s") as DecisionAnswer.Score
        assertEquals(2, s.mostLikely)
        assertEquals(1.73f, s.expected, 1e-6f)
    }
}
