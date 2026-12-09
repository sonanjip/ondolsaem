package io.github.taehunkim.ondolsaem.engine

import org.junit.Assert.assertEquals
import org.junit.Test

/** d1-Omni read only the first 16 questions (and only what fit the window) and answered 0 for the rest. */
class LiteRtDeciderPassesTest {
    @Test fun morePassesUntilAllAreRead() {
        val starts = mutableListOf<Int>()
        val read = LiteRtDecider.inPasses(40) { from -> starts += from; minOf(LiteRtDecider.MAX_HYPOTHESES_PER_PASS, 40 - from) }
        assertEquals(40, read)
        assertEquals(listOf(0, 16, 32), starts)
    }

    @Test fun aShortWindowTakesFewerPerPass() {
        assertEquals(10, LiteRtDecider.inPasses(10) { from -> minOf(3, 10 - from) })
    }

    @Test fun stopsWhenAPassReadsNothing() {
        assertEquals(5, LiteRtDecider.inPasses(9) { from -> if (from < 5) 5 else 0 })
    }
}
