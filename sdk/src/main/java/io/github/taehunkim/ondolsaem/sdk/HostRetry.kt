package io.github.taehunkim.ondolsaem.sdk

import kotlinx.coroutines.delay

/** The host process died while the client was connecting to it. */
internal class HostDiedException(cause: Throwable?) : Exception(cause)

/** Waits between connection attempts. A frozen host is killed a few ms after it refuses a call, so none is zero. */
internal val HOST_RETRY_DELAYS_MS = listOf(300L, 1_000L)

/**
 * Runs [connect] again when the host died under it: Android kills a frozen host that is called, and the next
 * connection starts a new one. Gives up with [HostUnavailableException.Reason.NO_ANSWER].
 */
internal suspend fun <T> retryOnHostDeath(pause: suspend (Long) -> Unit = { delay(it) }, connect: suspend () -> T): T {
    var deaths = 0
    while (true) {
        try {
            return connect()
        } catch (e: HostDiedException) {
            if (deaths >= HOST_RETRY_DELAYS_MS.size) {
                throw HostUnavailableException(HostUnavailableException.Reason.NO_ANSWER, "host died", e)
            }
            pause(HOST_RETRY_DELAYS_MS[deaths++])
        }
    }
}
