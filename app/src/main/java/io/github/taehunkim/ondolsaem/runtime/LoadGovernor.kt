package io.github.taehunkim.ondolsaem.runtime

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.PowerManager
import android.util.Log
import androidx.core.content.ContextCompat

/** How the models share the phone with its UI (Settings). */
enum class PerformanceMode {
    /** Full speed always. */
    MODEL_FIRST,
    /** Background work always rests between requests. */
    UI_FIRST,
    /** Rests while the screen is on; full speed with the screen off or on Always on Display. */
    AUTO,
}

/** Follows the screen, the temperature and the chosen [PerformanceMode], and says how much background work rests. */
class LoadGovernor(context: Context) {
    private val app = context.applicationContext
    private val power = app.getSystemService(PowerManager::class.java)

    @Volatile var mode = PerformanceMode.AUTO
        private set
    /** False on Always on Display too. */
    @Volatile private var screenOn = true
    @Volatile private var thermal = PowerManager.THERMAL_STATUS_NONE
    @Volatile private var onChange: () -> Unit = {}

    val cooldown = Cooldown { restRatio(mode, screenOn, thermal) }

    /** Whether GPU graphs that take a priority should yield to the UI. */
    val lowGpuPriority: Boolean get() = mode != PerformanceMode.MODEL_FIRST

    /** Starts listening; [onChange] runs after every change, so resting requests can look again. */
    fun start(onChange: () -> Unit) {
        this.onChange = onChange
        screenOn = power.isInteractive
        val filter = IntentFilter(Intent.ACTION_SCREEN_ON).apply { addAction(Intent.ACTION_SCREEN_OFF) }
        ContextCompat.registerReceiver(app, object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                screenOn = intent.action == Intent.ACTION_SCREEN_ON
                changed()
            }
        }, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
        power.addThermalStatusListener { thermal = it; changed() }
    }

    fun setMode(m: PerformanceMode) {
        mode = m
        changed()
    }

    private fun changed() {
        Log.i(TAG, "mode=$mode screenOn=$screenOn thermal=$thermal rest=${restRatio(mode, screenOn, thermal)}")
        onChange()
    }

    companion object {
        private const val TAG = "LoadGovernor"

        /** Rest per time worked for background requests. */
        fun restRatio(mode: PerformanceMode, screenOn: Boolean, thermal: Int): Float = when {
            mode == PerformanceMode.MODEL_FIRST -> 0f
            thermal >= PowerManager.THERMAL_STATUS_SEVERE -> 2f
            mode == PerformanceMode.UI_FIRST -> 1f
            !screenOn -> 0f
            thermal >= PowerManager.THERMAL_STATUS_MODERATE -> 2f
            else -> 1f
        }
    }
}
