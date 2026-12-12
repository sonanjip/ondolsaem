package io.github.taehunkim.ondolsaem.runtime

import io.github.taehunkim.ondolsaem.sdk.OndolSaem

/**
 * Runs one request at a time per model. Waiting interactive requests (chat, search query) always go first, in
 * arrival order. Waiting background requests (indexing) take turns by app: each app has its own queue and the apps
 * are served round-robin, so one app indexing thousands of files cannot hold off another app's indexing.
 * Background requests also wait out the [Cooldown] that follows background work; interactive ones never do.
 * Blocking: requests arrive on Binder threads.
 */
class PriorityGate(private val cooldown: Cooldown = Cooldown { 0f }) {
    private class Waiter(val owner: String) { var granted = false }

    private val lock = Object()
    private var busy = false
    private var holderIsBackground = false
    private var heldSince = 0L
    private val interactive = ArrayDeque<Waiter>()
    private val background = HashMap<String, ArrayDeque<Waiter>>()
    /** Apps with waiting background requests, next in turn first. */
    private val turns = ArrayDeque<String>()

    fun <T> run(priority: Int, owner: String = "", block: () -> T): T {
        acquire(priority, owner)
        try { return block() } finally { release() }
    }

    /** Blocks (interruptibly) until this request may run; pair with [release]. [owner]: the calling app. */
    fun acquire(priority: Int, owner: String = "") {
        synchronized(lock) {
            val w = Waiter(owner)
            if (priority == OndolSaem.PRIORITY_INTERACTIVE) interactive.addLast(w)
            else {
                background.getOrPut(owner) { ArrayDeque() }.addLast(w)
                if (owner !in turns) turns.addLast(owner)
            }
            grantNextLocked()
            try {
                while (!w.granted) {
                    val rest = if (!busy && turns.isNotEmpty()) cooldown.restLeftMs() else 0L
                    if (rest > 0) lock.wait(rest) else lock.wait()
                    if (!w.granted) grantNextLocked()
                }
            } catch (e: InterruptedException) {
                if (w.granted) freeLocked() else { remove(w); lock.notifyAll() }
                throw e
            }
        }
    }

    fun release() = synchronized(lock) { freeLocked() }

    /** The rest may have changed (screen, temperature, setting): waiting requests look again. */
    fun poke() = synchronized(lock) {
        grantNextLocked()
        lock.notifyAll()
    }

    private fun freeLocked() {
        if (holderIsBackground) cooldown.worked((System.nanoTime() - heldSince) / 1_000_000)
        busy = false
        grantNextLocked()
        // a resting waiter that was waiting without a time limit starts its timed wait
        lock.notifyAll()
    }

    private fun grantNextLocked() {
        if (busy) return
        var isBackground = false
        val next = interactive.removeFirstOrNull() ?: run {
            if (turns.isEmpty() || cooldown.restLeftMs() > 0) return
            isBackground = true
            nextBackground()
        } ?: return
        next.granted = true
        busy = true
        holderIsBackground = isBackground
        heldSince = System.nanoTime()
        lock.notifyAll()
    }

    private fun nextBackground(): Waiter? {
        val owner = turns.removeFirstOrNull() ?: return null
        val q = background.getValue(owner)
        val w = q.removeFirst()
        if (q.isEmpty()) background.remove(owner) else turns.addLast(owner)
        return w
    }

    private fun remove(w: Waiter) {
        if (interactive.remove(w)) return
        val q = background[w.owner] ?: return
        q.remove(w)
        if (q.isEmpty()) { background.remove(w.owner); turns.remove(w.owner) }
    }
}
