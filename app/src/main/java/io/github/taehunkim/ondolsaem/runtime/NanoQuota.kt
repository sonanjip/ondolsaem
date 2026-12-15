package io.github.taehunkim.ondolsaem.runtime

import android.content.SharedPreferences
import com.google.mlkit.genai.common.GenAiException

/** Gemini Nano refuses requests until its usage limit resets. */
class NanoCooldownException(val millis: Long) : Exception("Gemini Nano usage limit")

/** Remembers until when AICore's usage limit holds, across restarts of the host. */
class NanoQuota(private val prefs: SharedPreferences) {
    /** Test hook. */
    var clock: () -> Long = System::currentTimeMillis

    /** Milliseconds left of the limit, or 0. */
    fun remaining(): Long = (prefs.getLong(KEY, 0) - clock()).coerceAtLeast(0)

    @Synchronized fun record(e: GenAiException) {
        prefs.edit().putLong(KEY, maxOf(prefs.getLong(KEY, 0), clock() + waitMillis(e))).commit()
    }

    @Synchronized fun clear() { prefs.edit().remove(KEY).commit() }

    companion object {
        private const val KEY = "until"
        private const val DEFAULT_WAIT_MS = 3_600_000L

        fun isLimit(e: GenAiException) = e.errorCode == GenAiException.ErrorCode.PER_APP_BATTERY_USE_QUOTA_EXCEEDED

        /** Gemini Nano refused this one request as too long for its context window; no cooldown follows. */
        fun isTooLarge(e: GenAiException) = e.errorCode == GenAiException.ErrorCode.REQUEST_TOO_LARGE

        /** How long AICore asks to wait; an hour when it does not say. */
        fun waitMillis(e: GenAiException): Long = e.retryDelay?.toMillis()?.takeIf { it > 0 } ?: DEFAULT_WAIT_MS
    }
}
