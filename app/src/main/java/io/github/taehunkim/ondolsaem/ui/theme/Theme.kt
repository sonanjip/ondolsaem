package io.github.taehunkim.ondolsaem.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// Sonanjip shared tokens (ondolsaem). Fixed brand palette; no dynamic color.
private val LightScheme = lightColorScheme(
    primary = Color(0xFF934526), onPrimary = Color.White,
    primaryContainer = Color(0xFFEADCD1), onPrimaryContainer = Color(0xFF2C3543),
    secondary = Color(0xFF5B5B57), onSecondary = Color.White,
    secondaryContainer = Color(0xFFFFF9F0), onSecondaryContainer = Color(0xFF2C3543),
    background = Color(0xFFF8F4ED), onBackground = Color(0xFF2C3543),
    surface = Color(0xFFF8F4ED), onSurface = Color(0xFF2C3543),
    surfaceVariant = Color(0xFFFFF9F0), onSurfaceVariant = Color(0xFF5B5B57),
    surfaceContainerLowest = Color(0xFFF8F4ED), surfaceContainerLow = Color(0xFFFFF9F0),
    surfaceContainer = Color(0xFFFFF9F0), surfaceContainerHigh = Color(0xFFFFF9F0),
    surfaceContainerHighest = Color(0xFFF1EADF),
    outline = Color(0xFF7A7367), outlineVariant = Color(0xFFD7CEC1),
    error = Color(0xFFA72C32), onError = Color.White,
)

private val DarkScheme = darkColorScheme(
    primary = Color(0xFFFFB397), onPrimary = Color(0xFF1B1A18),
    primaryContainer = Color(0xFF4D3C34), onPrimaryContainer = Color(0xFFEEE7DE),
    secondary = Color(0xFFC9C0B6), onSecondary = Color(0xFF1B1A18),
    secondaryContainer = Color(0xFF282622), onSecondaryContainer = Color(0xFFEEE7DE),
    background = Color(0xFF1B1A18), onBackground = Color(0xFFEEE7DE),
    surface = Color(0xFF1B1A18), onSurface = Color(0xFFEEE7DE),
    surfaceVariant = Color(0xFF282622), onSurfaceVariant = Color(0xFFC9C0B6),
    surfaceContainerLowest = Color(0xFF1B1A18), surfaceContainerLow = Color(0xFF282622),
    surfaceContainer = Color(0xFF282622), surfaceContainerHigh = Color(0xFF282622),
    surfaceContainerHighest = Color(0xFF33302B),
    outline = Color(0xFF8C8478), outlineVariant = Color(0xFF4A443D),
    error = Color(0xFFFFB4AC), onError = Color(0xFF1B1A18),
)

/** Success tone for status text/icons (always paired with a label or icon). */
val SuccessLight = Color(0xFF345C45)
val SuccessDark = Color(0xFFA7D5B4)

private val Type = Typography(
    headlineMedium = TextStyle(fontSize = 28.sp, lineHeight = 36.sp, fontWeight = FontWeight.SemiBold),
    titleLarge = TextStyle(fontSize = 20.sp, lineHeight = 28.sp, fontWeight = FontWeight.SemiBold),
    bodyLarge = TextStyle(fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Normal),
    bodyMedium = TextStyle(fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Normal),
    bodySmall = TextStyle(fontSize = 13.sp, lineHeight = 18.sp, fontWeight = FontWeight.Normal),
    labelMedium = TextStyle(fontSize = 13.sp, lineHeight = 18.sp, fontWeight = FontWeight.Medium),
    labelSmall = TextStyle(fontSize = 13.sp, lineHeight = 18.sp, fontWeight = FontWeight.Medium),
)

private val AppShapes = Shapes(
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(24.dp),
)

@Composable
fun AppTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (dark) DarkScheme else LightScheme,
        typography = Type,
        shapes = AppShapes,
        content = content,
    )
}
