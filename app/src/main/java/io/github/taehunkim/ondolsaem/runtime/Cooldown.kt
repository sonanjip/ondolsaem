package io.github.taehunkim.ondolsaem.runtime

/**
 * The rest background requests take after background work, shared by every model: after [worked] ms of work the
 * next background request waits `worked * ratio` ms (at most [MAX_REST_MS]), so indexing holds the GPU and memory
 * bus about 1 / (1 + ratio) of the time. [ratio] is read on every check: a rest ends at once when it drops to 0.
 */
class Cooldown(
    private val now: () -> Long = { System.nanoTime() / 1_000_000 },
    private val ratio: () -> Float,
) {
    private var from = 0L
    private var work = 0L

    @Synchronized fun worked(ms: Long) {
        val r = ratio()
        // keep what is left of an earlier, longer rest
        work = maxOf(ms, if (r > 0f) (restLeftMs() / r).toLong() else 0L)
        from = now()
    }

    @Synchronized fun restLeftMs(): Long =
        (minOf((work * ratio()).toLong(), MAX_REST_MS) - (now() - from)).coerceAtLeast(0)

    companion object {
        /** Long requests (a whole recording) do not rest as long as they ran. */
        const val MAX_REST_MS = 10_000L
    }
}
