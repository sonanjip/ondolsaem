package io.github.taehunkim.ondolsaem.runtime

import io.github.taehunkim.ondolsaem.runtime.LoadGovernor.Companion.restRatio
import io.github.taehunkim.ondolsaem.runtime.PerformanceMode.AUTO
import io.github.taehunkim.ondolsaem.runtime.PerformanceMode.MODEL_FIRST
import io.github.taehunkim.ondolsaem.runtime.PerformanceMode.UI_FIRST
import org.junit.Assert.assertEquals
import org.junit.Test

class LoadGovernorTest {
    private val none = 0
    private val moderate = 2
    private val severe = 3

    @Test fun modelFirstNeverRests() {
        for (screen in listOf(true, false)) for (t in listOf(none, moderate, severe)) assertEquals(0f, restRatio(MODEL_FIRST, screen, t))
    }

    @Test fun uiFirstRestsEvenWithTheScreenOffAndMoreWhenHot() {
        for (screen in listOf(true, false)) {
            assertEquals(1f, restRatio(UI_FIRST, screen, moderate))
            assertEquals(2f, restRatio(UI_FIRST, screen, severe))
        }
    }

    @Test fun autoRunsFullSpeedWithTheScreenOffUnlessVeryHot() {
        assertEquals(1f, restRatio(AUTO, true, none))
        assertEquals(2f, restRatio(AUTO, true, moderate))
        assertEquals(0f, restRatio(AUTO, false, none))
        assertEquals(0f, restRatio(AUTO, false, moderate))
        assertEquals(2f, restRatio(AUTO, false, severe))
    }

    private fun assertEquals(expected: Float, actual: Float) = assertEquals(expected, actual, 0f)
}
