package io.github.taehunkim.ondolsaem.sdk

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class HostRetryTest {
    private var tries = 0
    private val pauses = ArrayList<Long>()

    /** Dies [deaths] times, then answers. */
    private fun connect(deaths: Int): String = runBlocking {
        retryOnHostDeath(pause = { pauses += it }) {
            if (tries++ < deaths) throw HostDiedException(null)
            "host"
        }
    }

    @Test fun aHostThatDiesWhileConnectingIsTriedAgain() {
        assertEquals("host", connect(deaths = 1))
        assertEquals(2, tries)
    }

    @Test fun theSecondRetryWaitsLonger() {
        assertEquals("host", connect(deaths = 2))
        assertEquals(listOf(300L, 1_000L), pauses)
    }

    @Test fun aHostThatKeepsDyingDoesNotAnswer() {
        val e = assertThrows(HostUnavailableException::class.java) { connect(deaths = 99) }
        assertEquals(HostUnavailableException.Reason.NO_ANSWER, e.reason)
        assertEquals(3, tries)
    }

    @Test fun otherFailuresAreNotRetried() {
        for (failure in listOf(HostUnavailableException(HostUnavailableException.Reason.NOT_INSTALLED), CancellationException("stop"))) {
            tries = 0
            val e = assertThrows(failure.javaClass) {
                runBlocking { retryOnHostDeath(pause = { pauses += it }) { tries++; throw failure } }
            }
            assertEquals(failure.message, e.message)
            assertEquals(1, tries)
        }
        assertEquals(emptyList<Long>(), pauses)
    }
}
