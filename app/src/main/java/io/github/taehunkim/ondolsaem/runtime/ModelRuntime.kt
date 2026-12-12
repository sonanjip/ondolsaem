package io.github.taehunkim.ondolsaem.runtime

import android.content.Context
import android.os.Debug
import io.github.taehunkim.ondolsaem.ModelInfo
import io.github.taehunkim.ondolsaem.catalog.ModelCatalog
import io.github.taehunkim.ondolsaem.catalog.ModelCategories
import io.github.taehunkim.ondolsaem.catalog.ModelSource
import io.github.taehunkim.ondolsaem.catalog.ModelSpec
import io.github.taehunkim.ondolsaem.download.ModelManager
import io.github.taehunkim.ondolsaem.engine.ChatModel
import io.github.taehunkim.ondolsaem.engine.Decider
import io.github.taehunkim.ondolsaem.engine.NliDecider
import io.github.taehunkim.ondolsaem.engine.LiteRtDecider
import io.github.taehunkim.ondolsaem.engine.MediaPipeDecider
import io.github.taehunkim.ondolsaem.engine.CascadeDecider
import io.github.taehunkim.ondolsaem.engine.Embedder
import io.github.taehunkim.ondolsaem.engine.FaceEngine
import io.github.taehunkim.ondolsaem.engine.GeminiNanoChatModel
import io.github.taehunkim.ondolsaem.engine.SFaceEngine
import io.github.taehunkim.ondolsaem.engine.EmbeddingGemma2Embedder
import io.github.taehunkim.ondolsaem.engine.ImageGenEngine
import io.github.taehunkim.ondolsaem.engine.IrisEngine
import io.github.taehunkim.ondolsaem.engine.LiteRtChatModel
import io.github.taehunkim.ondolsaem.engine.MlKitOcrEngine
import io.github.taehunkim.ondolsaem.engine.NpuTarget
import io.github.taehunkim.ondolsaem.engine.OcrEngine
import io.github.taehunkim.ondolsaem.engine.SherpaSpeech
import io.github.taehunkim.ondolsaem.engine.SpeechTools
import io.github.taehunkim.ondolsaem.sdk.OndolSaem.Categories
import io.github.taehunkim.ondolsaem.settings.HostSettings
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.first
import java.io.File

/** The category has no usable model (not selected, not downloaded, or not implemented). */
class ModelNotReadyException(val category: String, message: String) : Exception(message)

/**
 * Loads each category's active model on demand and unloads it by that category's [Residency]. One resident
 * model per category; changing the active model replaces it.
 */
/** Backend name of an engine running on the NPU. */
const val NPU_BACKEND = "NPU"

/** Added to a model's version when its vectors come from the NPU build. */
const val NPU_VERSION_OFFSET = 1000

fun embeddingVersion(spec: ModelSpec?, onNpu: Boolean): Int = (spec?.version ?: 0) + if (onNpu) NPU_VERSION_OFFSET else 0

class ModelRuntime(
    private val context: Context,
    private val manager: ModelManager,
    private val settings: HostSettings,
    scope: CoroutineScope,
    cooldown: Cooldown = Cooldown { 0f },
    private val lowGpuPriority: () -> Boolean = { false },
) {
    private fun policy(category: String): suspend () -> Residency = { settings.residency(category).first() }

    /** Process PSS in kB; the growth while loading is shown as the model's memory. */
    private val measure: () -> Long? = { runCatching { Debug.getPss() }.getOrNull() }

    val embedding = LeasedResource<Embedder>("embedding", scope, { it.backend.ifEmpty { null } }, measure, policy = policy(Categories.EMBEDDING))
    val llm = LeasedResource<ChatModel>("llm", scope, { it.backend.ifEmpty { null } }, measure, policy = policy(Categories.LLM))
    val ocrRes = LeasedResource<OcrEngine>("ocr", scope, measure = measure, policy = policy(Categories.OCR))
    val asr = LeasedResource<SpeechTools>("asr", scope, measure = measure, policy = policy(Categories.ASR))
    val face = LeasedResource<FaceEngine>("face", scope, measure = measure, policy = policy(Categories.FACE))
    val decision = LeasedResource<Decider>("decision", scope, measure = measure, policy = policy(Categories.DECISION))
    val imageGen = LeasedResource<ImageGenEngine>("image_gen", scope, { it.backend.ifEmpty { null } }, measure, policy = policy(Categories.IMAGE_GEN))

    val resources: Map<String, LeasedResource<*>> = mapOf(
        Categories.EMBEDDING to embedding, Categories.LLM to llm, Categories.OCR to ocrRes, Categories.ASR to asr,
        Categories.FACE to face, Categories.DECISION to decision, Categories.IMAGE_GEN to imageGen,
    )

    /** One request at a time per category, interactive first, background requests round-robin by app. */
    val gates: Map<String, PriorityGate> = resources.keys.associateWith { PriorityGate(cooldown) }

    private val litertCache get() = File(context.cacheDir, "litertlm")

    /** Test hooks. */
    var embedderFactory: suspend (spec: ModelSpec, file: File, npu: NpuTarget?) -> Embedder? = { spec, file, npu ->
        when (spec.id) {
            "eg2-440m", "eg2-740m" -> EmbeddingGemma2Embedder.load(spec.id, file, litertCache, npu = npu)
            else -> null
        }
    }
    var chatFactory: suspend (spec: ModelSpec, file: File, contextTokens: Int, npu: NpuTarget?) -> ChatModel? = { spec, file, ctx, npu ->
        when (spec.source) {
            is ModelSource.AiCore -> GeminiNanoChatModel.load(manager.aiCore, ctx)
            else -> LiteRtChatModel.load(file, litertCache, spec.vision, ctx, npu, audio = spec.audio)
        }
    }

    /** The NPU build to try first for [spec], when NPU use is on and the build and its libraries are on the phone. */
    private suspend fun npu(spec: ModelSpec): NpuTarget? = if (settings.useNpu.first()) manager.npuTarget(spec) else null
    var ocrFactory: suspend (spec: ModelSpec) -> OcrEngine = { MlKitOcrEngine(it.id) }
    var faceFactory: suspend (spec: ModelSpec, file: File) -> FaceEngine? = { spec, file ->
        when (spec.id) {
            "face-sface" -> SFaceEngine(spec.id, file)
            else -> null
        }
    }
    var deciderFactory: suspend (spec: ModelSpec, dir: File, file: File) -> Decider? = { spec, dir, file ->
        when (spec.id) {
            "nli-mdeberta-v3-w8", "nli-mdeberta-v3-q4" -> NliDecider(spec.id, file, File(dir, "tokenizer.json"))
            "d1-omni-2b" -> LiteRtDecider(spec.id, dir, lowGpuPriority())
            // the text is cut to about the token window (Korean ~2 characters per token)
            "decide-gemma4-e2b" -> MediaPipeDecider(spec.id, context, file, maxTokens = 1024, maxChars = 1800)
            "decide-eg2-740m" -> MediaPipeDecider(spec.id, context, file, maxTokens = 512, maxChars = 900)
            "decide-eg2-gemma4" -> {
                val gemma = ModelCatalog.byId("chat-gemma4-e2b")?.let(manager::modelFile)
                CascadeDecider(spec.id, MediaPipeDecider(spec.id, context, file, maxTokens = 512, maxChars = 900)) {
                    MediaPipeDecider(spec.id, context, gemma ?: error("Gemma 4 E2B is not installed"), maxTokens = 1024, maxChars = 1800)
                }
            }
            else -> null
        }
    }
    var imageGenFactory: suspend (spec: ModelSpec, dir: File) -> ImageGenEngine? = { spec, dir -> IrisEngine.load(spec.id, dir, lowGpuPriority) }
    var speechFactory: suspend (asrDir: File?) -> SpeechTools = { SherpaSpeech(context, it, 2) }

    suspend fun activeSpec(category: String): ModelSpec? = ModelCatalog.byId(settings.activeModelId(category).first())

    /**
     * Evicts idle heavy models (LLM, Image Gen, and the [HEAVY_DECISION] decision models) before loading another heavy model
     * to prevent out-of-memory crashes on mobile devices.
     */
    suspend fun evictIdleHeavyModels(exceptCategory: String) {
        val heavy = listOf(Categories.LLM, Categories.IMAGE_GEN, Categories.DECISION)
        for (cat in heavy) {
            if (cat == exceptCategory) continue
            if (cat == Categories.DECISION) {
                val decSpec = activeSpec(Categories.DECISION)
                if (decSpec?.id !in HEAVY_DECISION) continue
            }
            val res = resources[cat]
            if (res != null && res.isLoaded) {
                val trimmed = res.trim()
                if (trimmed) {
                    System.gc()
                }
            }
        }
    }

    /** Test hook: treat models as downloaded. */
    var readyOverride: ((ModelSpec) -> Boolean)? = null

    private suspend fun usable(spec: ModelSpec?): Boolean {
        if (spec == null || spec.source is ModelSource.Planned) return false
        readyOverride?.let { return it(spec) }
        if (spec.source is ModelSource.AiCore) manager.ensureAiCoreStatus()
        return manager.isReady(spec)
    }

    private fun effectiveContextTokens(spec: ModelSpec?, configured: Int): Int =
        Companion.effectiveContextTokens(spec, configured)

    /** Models whose NPU build failed to load or run this process: they serve their CPU/GPU build. */
    private val npuFellBack = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()

    /** After an NPU build or the NPU setting changed: try the NPU again. */
    fun resetNpuFallbacks() = npuFellBack.clear()

    /** Last embedding version that answered a request (null before the first). */
    @Volatile private var servedEmbeddingVersion: Int? = null

    /**
     * The version an embedding answered with: NPU builds give other vectors than the CPU/GPU build (cosine 0.75-0.92
     * on a Galaxy Z Fold7), so they are another version and clients re-index. True when it differs from the last one.
     */
    fun servedEmbedding(spec: ModelSpec?, embedder: Embedder, npuWanted: Boolean): Pair<Int, Boolean> {
        val onNpu = embedder.backend == NPU_BACKEND
        if (npuWanted && !onNpu && spec != null) npuFellBack.add(spec.id)
        val v = embeddingVersion(spec, onNpu)
        val before = servedEmbeddingVersion
        servedEmbeddingVersion = v
        return v to (before != null && before != v)
    }

    /** Whether the embedder of [spec] runs (or will run, when not loaded) on its NPU build. */
    suspend fun embeddingOnNpu(spec: ModelSpec): Boolean {
        var loaded: Boolean? = null
        embedding.ifLoaded { loaded = it.backend == NPU_BACKEND }
        return loaded ?: (npu(spec) != null && spec.id !in npuFellBack)
    }

    /** What [category] serves right now (id empty when nothing is selected). */
    suspend fun modelInfo(category: String): ModelInfo {
        val spec = activeSpec(category)
        return ModelInfo().apply {
            this.category = category
            id = spec?.id.orEmpty()
            displayName = spec?.displayName.orEmpty()
            version = if (category == Categories.EMBEDDING && spec != null) embeddingVersion(spec, embeddingOnNpu(spec)) else spec?.version ?: 0
            ready = usable(spec)
            audio = spec?.audio == true
            vision = spec?.vision == true
            contextTokens = if (category == Categories.LLM) effectiveContextTokens(spec, settings.chatContextTokens.first()) else 0
        }
    }

    private suspend fun requireSpec(category: String): ModelSpec {
        val spec = activeSpec(category)
        if (!usable(spec)) throw ModelNotReadyException(category, "no ${category} model installed (${spec?.id ?: "none"})")
        return spec!!
    }

    suspend fun embedder(owner: String): Lease<Embedder> {
        val spec = requireSpec(Categories.EMBEDDING)
        val file = manager.file(spec) ?: File("")
        val npu = npu(spec)?.takeIf { spec.id !in npuFellBack }
        return embedding.acquire(spec.id + if (npu != null) "|npu" else "", owner) { embedderFactory(spec, file, npu) }
            ?: throw ModelNotReadyException(Categories.EMBEDDING, "unsupported embedding model ${spec.id}")
    }

    suspend fun chat(owner: String): Lease<ChatModel> {
        evictIdleHeavyModels(Categories.LLM)
        val spec = requireSpec(Categories.LLM)
        val file = manager.file(spec) ?: File("")
        val ctx = effectiveContextTokens(spec, settings.chatContextTokens.first())
        val npu = if (spec.source is ModelSource.AiCore) null else npu(spec)
        return llm.acquire("${spec.id}|$ctx" + if (npu != null) "|npu" else "", owner) { chatFactory(spec, file, ctx, npu) }
            ?: throw ModelNotReadyException(Categories.LLM, "chat model ${spec.id} did not load")
    }

    suspend fun ocr(owner: String): Lease<OcrEngine> {
        val spec = requireSpec(Categories.OCR)
        return ocrRes.acquire(spec.id, owner) { ocrFactory(spec) }!!
    }

    /** Voice activity detection always works; recognition only when the active ASR model is installed. */
    suspend fun speech(owner: String): Lease<SpeechTools> {
        val spec = activeSpec(Categories.ASR)?.takeIf { usable(it) }
        return asr.acquire(spec?.id ?: "vad-only", owner) { speechFactory(spec?.let(manager::dir)) }!!
    }

    suspend fun faces(owner: String): Lease<FaceEngine> {
        val spec = requireSpec(Categories.FACE)
        val file = manager.file(spec) ?: File("")
        return face.acquire(spec.id, owner) { faceFactory(spec, file) }
            ?: throw ModelNotReadyException(Categories.FACE, "unsupported face model ${spec.id}")
    }

    suspend fun decider(owner: String): Lease<Decider> {
        val spec = requireSpec(Categories.DECISION)
        if (spec.id in HEAVY_DECISION) {
            evictIdleHeavyModels(Categories.DECISION)
        }
        val file = manager.modelFile(spec) ?: File("")
        return decision.acquire(spec.id, owner) { deciderFactory(spec, manager.dir(spec), file) }
            ?: throw ModelNotReadyException(Categories.DECISION, "unsupported decision model ${spec.id}")
    }

    suspend fun imageGen(owner: String): Lease<ImageGenEngine> {
        evictIdleHeavyModels(Categories.IMAGE_GEN)
        val spec = requireSpec(Categories.IMAGE_GEN)
        return imageGen.acquire(spec.id, owner) { imageGenFactory(spec, manager.dir(spec)) }
            ?: throw ModelNotReadyException(Categories.IMAGE_GEN, "image generation model ${spec.id} did not load")
    }

    /** A lease on [category]'s model (loads it now). */
    suspend fun lease(category: String, owner: String): Lease<*> = when (category) {
        Categories.EMBEDDING -> embedder(owner)
        Categories.LLM -> chat(owner)
        Categories.OCR -> ocr(owner)
        Categories.ASR -> speech(owner)
        Categories.FACE -> faces(owner)
        Categories.DECISION -> decider(owner)
        Categories.IMAGE_GEN -> imageGen(owner)
        else -> throw ModelNotReadyException(category, "unknown category $category")
    }

    /** The active model changed or was deleted: unload the old one even if in use. */
    suspend fun unload(category: String) { resources[category]?.closeNow() }

    /** Unloads idle models; [includeKept] also those set to stay loaded. Returns how many were unloaded. */
    suspend fun trim(includeKept: Boolean): Int {
        var n = 0
        for ((cat, res) in resources) {
            if (!includeKept && settings.residency(cat).first() == Residency.KEEP) continue
            if (res.trim()) n++
        }
        return n
    }

    suspend fun reapplyPolicies() { resources.values.forEach { it.reapplyPolicy() } }

    /** True while at least one model whose category is set to [Residency.KEEP] is loaded. */
    val keptModelLoaded: Flow<Boolean> = combine(
        ModelCategories.all.map { cat ->
            combine(resources.getValue(cat.id).state, settings.residency(cat.id)) { s, r -> s != null && r == Residency.KEEP }
        },
    ) { flags -> flags.any { it } }

    companion object {
        /** Decision models that take a chat-model-sized share of memory: idle heavy models are unloaded first. */
        val HEAVY_DECISION = setOf("d1-omni-2b", "decide-gemma4-e2b", "decide-eg2-gemma4")

        /** Caps the configured chat context window to Gemini Nano's AICore limit when selected. */
        internal fun effectiveContextTokens(spec: ModelSpec?, configured: Int): Int =
            if (spec?.source is ModelSource.AiCore) minOf(configured, GeminiNanoChatModel.MAX_CONTEXT_TOKENS) else configured
    }
}
