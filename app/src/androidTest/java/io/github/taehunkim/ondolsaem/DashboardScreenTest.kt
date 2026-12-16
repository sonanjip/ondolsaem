package io.github.taehunkim.ondolsaem

import android.os.SystemClock
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.Test

class DashboardScreenTest {
    @get:Rule val rule = createAndroidComposeRule<MainActivity>()

    @Test fun showsMemoryAndOpensModelCatalog() {
        val context = rule.activity
        val settings = (context.application as OndolSaemApp).container.settings
        runBlocking { settings.setOnboardingDone(true) }
        val capture = InstrumentationRegistry.getArguments().getString("capture") == "true"
        fun hold() { if (capture) SystemClock.sleep(3_200) }

        rule.waitUntil(10_000) {
            runCatching { rule.onNodeWithTag("dashboard").assertIsDisplayed() }.isSuccess
        }
        rule.onNodeWithText(context.getString(R.string.dash_device)).assertIsDisplayed()
        rule.onNodeWithText(context.getString(R.string.dash_readiness)).assertIsDisplayed()
        hold()
        rule.onNodeWithTag("tab_1").performClick()
        rule.onNodeWithTag("models").assertIsDisplayed()
        hold()
        rule.onNodeWithTag("models").performTouchInput { swipeUp() }
        hold()
    }
}
