package io.github.taehunkim.ondolsaem.spike

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import com.google.mediapipe.tasks.decision.BooleanQuestion
import com.google.mediapipe.tasks.decision.ChoiceQuestion
import com.google.mediapipe.tasks.decision.DecisionMaker
import com.google.mediapipe.tasks.decision.DecisionMakerDelegate
import com.google.mediapipe.tasks.decision.DecisionMakerOptions
import io.github.taehunkim.ondolsaem.engine.Decider
import io.github.taehunkim.ondolsaem.engine.NliDecider
import io.github.taehunkim.ondolsaem.sdk.Decisions
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.concurrent.thread

/**
 * Spike only (branch spike/decision-maker): runs assets/decision-eval.json against one decision model and writes
 * files/decision-eval/<name>.jsonl (one line per question, with probability and time).
 *
 * adb shell am broadcast -n io.github.taehunkim.ondolsaem/.spike.DecideSpikeReceiver \
 *   --es name gemma4-e2b --es engine dm --es path models/chat-gemma4-e2b/gemma-4-E2B-it.litertlm \
 *   [--ei tokens 512] [--es delegate CPU|GPU]
 * engine nli: --es path models/nli-mdeberta-v3-w8/nli-w8/model.onnx --es tokenizer models/nli-mdeberta-v3-w8/tokenizer.json
 * Progress in logcat tag DecideSpike; "done" when finished.
 */
class DecideSpikeReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val args = Args(
            name = intent.getStringExtra("name") ?: "run",
            engine = intent.getStringExtra("engine") ?: "dm",
            path = File(context.filesDir, intent.getStringExtra("path") ?: error("path")),
            tokenizer = intent.getStringExtra("tokenizer")?.let { File(context.filesDir, it) },
            tokens = intent.getIntExtra("tokens", 512),
            delegate = DecisionMakerDelegate.valueOf(intent.getStringExtra("delegate") ?: "CPU"),
            examples = intent.getBooleanExtra("examples", false),
            bool = intent.getStringExtra("bool") ?: "typed",
        )
        // runs longer than a broadcast may (60 s): start the app's activity first so the process stays in the foreground
        thread(name = "decide-spike") {
            try {
                when {
                    intent.getBooleanExtra("jsoncheck", false) -> jsonCheck(context, args)
                    intent.getBooleanExtra("d1check", false) -> d1Check(context)
                    intent.getBooleanExtra("json", false) -> jsonProbe(context, args)
                    else -> Bench(context, args).run()
                }
            } catch (t: Throwable) { Log.e(TAG, "failed", t) }
        }
    }

    data class Args(val name: String, val engine: String, val path: File, val tokenizer: File?, val tokens: Int, val delegate: DecisionMakerDelegate, val examples: Boolean, val bool: String = "typed")

    /** One model behind the two operations the eval needs. */
    private interface Model : AutoCloseable {
        fun yes(text: String, topic: String, description: String): Float
        /** Probability per key of [options] (which ends with [NONE]). */
        fun choose(text: String, options: Map<String, String>): Map<String, Float>
    }

    private class DeciderModel(context: Context, id: String, private val tags: Map<String, String>) : Model {
        private val d: Decider = run {
            val c = (context.applicationContext as io.github.taehunkim.ondolsaem.OndolSaemApp).container
            val spec = io.github.taehunkim.ondolsaem.catalog.ModelCatalog.byId(id) ?: error("no model $id")
            kotlinx.coroutines.runBlocking {
                c.runtime.deciderFactory(spec, c.modelManager.dir(spec), c.modelManager.modelFile(spec) ?: error("no file")) ?: error("no decider")
            }
        }
        private var text: String? = null
        private var answers = emptyMap<String, Float>()
        override fun yes(text: String, topic: String, description: String): Float {
            if (text != this.text) {
                val keys = tags.keys.toList()
                val p = d.entail(text, keys.map { Decisions.hypothesis(it, tags[it]) })
                answers = keys.zip(p.toList()).toMap(); this.text = text
            }
            return answers[topic] ?: d.entail(text, listOf(Decisions.hypothesis(topic, description)))[0]
        }
        override fun choose(text: String, options: Map<String, String>): Map<String, Float> =
            (d.decide(text, mapOf("c" to io.github.taehunkim.ondolsaem.sdk.DecisionQuestion.Choice(options))).getValue("c")
                as io.github.taehunkim.ondolsaem.sdk.DecisionAnswer.Choice).probabilities
        override fun close() = d.close()
    }

    private class NliModel(a: Args) : Model {
        private val d = NliDecider(a.name, a.path, a.tokenizer!!)
        override fun yes(text: String, topic: String, description: String) = d.entail(text, listOf(Decisions.hypothesis(topic, description)))[0]
        override fun choose(text: String, options: Map<String, String>): Map<String, Float> {
            val tags = options.keys.filter { it != NONE }
            val p = d.entail(text, tags.map { Decisions.hypothesis(it, options[it]) })
            // the way a client would pick one with entail: best tag, or none when nothing reaches 0.5
            val best = p.max()
            return tags.mapIndexed { i, t -> t to p[i] }.toMap() + (NONE to if (best < 0.5f) 1f else 0f)
        }
        override fun close() = d.close()
    }

    /** [examples]: tag -> example texts; when given, questions are fitted from them (MediaPipe fitted heads). */
    private class DmModel(context: Context, a: Args, private val examples: Map<String, List<String>>?) : Model {
        private val dm = DecisionMaker.createFromOptions(
            context, DecisionMakerOptions.builder().setModelPath(a.path.absolutePath).setMaxNumTokens(a.tokens).setDelegate(a.delegate).build(),
        )
        private val booleans = HashMap<String, BooleanQuestion>()
        private val choices = HashMap<Map<String, String>, ChoiceQuestion>()
        private val bool = a.bool
        private val prewarmedJson = HashSet<String>()
        /** Gallery's form: yes/no as a two-way choice between a "yes" and a "no" description, or its `yes_no` JSON type. */
        private fun contrast(text: String, topic: String, description: String): Float {
            val yesD = Decisions.hypothesis(topic, description)
            val noD = "이 글은 ${topic}와 관련 없는 다른 내용이다."
            if (bool == "contrast") {
                val q = choices.getOrPut(mapOf("yes" to yesD, "no" to noD)) { ChoiceQuestion.withDescriptions(mapOf("yes" to yesD, "no" to noD)).also { dm.prewarm(it) } }
                return dm.evaluate(text, q).probabilities.getValue("yes")
            }
            val qs = JSONObject().put("q", JSONObject().put("type", "yes_no").put("prompt", yesD).put("yes_description", yesD).put("no_description", noD))
            if (prewarmedJson.add(qs.toString())) dm.prewarmJson(JSONObject().put("state", "").put("questions", qs).toString())
            val r = JSONObject(dm.evaluateJson(JSONObject().put("state", text).put("questions", qs).toString())).getJSONObject("results").getJSONObject("q")
            return r.getDouble("probability").toFloat()
        }
        private val priors = HashMap<String, Float>()
        private fun logit(p: Float) = kotlin.math.ln(p.coerceIn(1e-4f, 1 - 1e-4f) / (1 - p.coerceIn(1e-4f, 1 - 1e-4f)))
        /** The question's own baseline: its mean answer over a few neutral texts (no labels needed). */
        private fun prior(q: BooleanQuestion, key: String) = priors.getOrPut(key) {
            NEUTRAL.map { dm.evaluate(it, q).probabilityTrue }.average().toFloat()
        }
        override fun yes(text: String, topic: String, description: String): Float {
            if (bool == "prior") {
                val q = booleans.getOrPut(topic) { BooleanQuestion(Decisions.hypothesis(topic, description)).also { dm.prewarm(it) } }
                val p = dm.evaluate(text, q).probabilityTrue
                val l = logit(p) - logit(prior(q, topic))
                return (1 / (1 + kotlin.math.exp(-l)))
            }
            if (bool == "jsonprior") {
                val qs = JSONObject().put("q", JSONObject().put("type", "noul").put("condition", Decisions.hypothesis(topic, description)).put("normalize_prior", true))
                if (prewarmedJson.add(qs.toString())) dm.prewarmJson(JSONObject().put("state", "").put("questions", qs).toString())
                return JSONObject(dm.evaluateJson(JSONObject().put("state", text).put("questions", qs).toString())).getJSONObject("results").getJSONObject("q").getDouble("probability").toFloat()
            }
            if (bool != "typed") return contrast(text, topic, description)
            val q = booleans.getOrPut(topic) { (if (examples?.containsKey(topic) == true) BooleanQuestion(
                condition = Decisions.hypothesis(topic, description),
                positiveExamples = examples.getValue(topic),
                negativeExamples = examples.filterKeys { it != topic }.values.flatten(),
            ) else BooleanQuestion(Decisions.hypothesis(topic, description))).also { dm.prewarm(it) } }
            return dm.evaluate(text, q).probabilityTrue
        }
        override fun choose(text: String, options: Map<String, String>): Map<String, Float> {
            val q = choices.getOrPut(options) { (if (examples != null) ChoiceQuestion.withExamples(
                examples = options.keys.filter { it in examples }.associateWith { examples.getValue(it) },
                descriptions = options.filterKeys { it in examples },
            ) else ChoiceQuestion.withDescriptions(options)).also { dm.prewarm(it) } }
            return dm.evaluate(text, q).probabilities
        }
        override fun close() = dm.close()
    }

    private class Bench(private val context: Context, private val a: Args) {
        fun run() {
            val eval = JSONObject(context.assets.open("decision-eval.json").bufferedReader().readText())
            val tagsJson = eval.getJSONObject("tags")
            val tags = tagsJson.keys().asSequence().associateWith { tagsJson.getString(it) }
            val options = LinkedHashMap(tags).apply { put(NONE, "위 어느 것에도 해당하지 않는 일상 메모") }
            val out = File(context.filesDir, "decision-eval/${a.name}.jsonl").apply { parentFile!!.mkdirs(); delete() }
            fun write(o: JSONObject) = out.appendText(o.toString() + "\n")

            var t = System.nanoTime()
            val examples = if (!a.examples) null else eval.getJSONObject("examples").let { ex ->
                ex.keys().asSequence().associateWith { k -> ex.getJSONArray(k).let { arr -> (0 until arr.length()).map { arr.getString(it) } } }
            }
            val model: Model = when (a.engine) {
                "nli" -> NliModel(a)
                // a catalog decision model as the app loads it (--es path <model id>); all tags of a note in one call
                "decider" -> DeciderModel(context, a.path.name, tags)
                else -> DmModel(context, a, examples)
            }
            write(JSONObject().put("kind", "load").put("ms", ms(t)).put("delegate", a.delegate.name))
            Log.i(TAG, "${a.name} load ${ms(t)} ms")
            model.use { m ->
                val notes = eval.getJSONArray("notes")
                for (i in 0 until notes.length()) {
                    val n = notes.getJSONObject(i)
                    val text = n.getString("text")
                    val gold = n.getJSONArray("tags").let { arr -> (0 until arr.length()).map { arr.getString(it) }.toSet() }
                    for ((tag, desc) in tags) {
                        t = System.nanoTime(); val p = m.yes(text, tag, desc)
                        write(JSONObject().put("kind", "tag").put("note", i).put("tag", tag).put("gold", tag in gold).put("p", p).put("ms", ms(t)))
                    }
                    t = System.nanoTime(); val probs = m.choose(text, options); val ct = ms(t)
                    write(JSONObject().put("kind", "choice").put("note", i).put("gold", JSONArray(gold.ifEmpty { setOf(NONE) }.toList()))
                        .put("probs", JSONObject(probs.mapValues { it.value.toDouble() })).put("ms", ct))
                    Log.i(TAG, "${a.name} note $i: ${probs.maxBy { it.value }.key} ($ct ms) gold=$gold")
                }
                val files = eval.getJSONArray("files")
                for (i in 0 until files.length()) {
                    val f = files.getJSONObject(i)
                    t = System.nanoTime(); val p = m.yes(f.getString("premise"), f.getString("query"), "")
                    write(JSONObject().put("kind", "file").put("i", i).put("gold", f.getBoolean("yes")).put("p", p).put("ms", ms(t)))
                }
            }
            Log.i(TAG, "${a.name} done")
        }
    }

    /** d1-Omni: 20 questions in one call (it read 16 per pass and answered 0 for the rest), and a long text. */
    private fun d1Check(context: Context) {
        val d = io.github.taehunkim.ondolsaem.engine.LiteRtDecider("d1-omni-2b", File(context.filesDir, "models/d1-omni-2b"))
        d.use {
            val topics = listOf("영수증", "여행", "업무", "요리", "운동", "건강", "가족", "공부", "음악", "영화", "쇼핑", "자동차", "날씨", "반려동물", "독서", "게임", "투자", "부동산", "육아", "취미")
            val hs = topics.map { Decisions.hypothesis(it) }
            var t = System.nanoTime()
            val p = d.entail("김밥천국 강남점 카드 결제 영수증 합계 12,000원", hs)
            Log.i(TAG, "d1 20 questions ${ms(t)} ms: " + topics.zip(p.toList()).joinToString { (k, v) -> "$k=%.2f".format(v) })
            t = System.nanoTime()
            val long = "회의록: 신규 기능 출시 일정과 담당자를 정했다. " + "다음 분기 로드맵과 예산을 검토했다. ".repeat(400)
            val q = d.entail(long, listOf(Decisions.hypothesis("업무"), Decisions.hypothesis("요리")))
            Log.i(TAG, "d1 long text ${ms(t)} ms: 업무=%.2f 요리=%.2f".format(q[0], q[1]))
        }
        Log.i(TAG, "d1check done")
    }

    /** Typed evaluate against evaluateJson for the same questions, and which score fields evaluateJson takes. */
    private fun jsonCheck(context: Context, a: Args) {
        val dm = DecisionMaker.createFromOptions(context, DecisionMakerOptions.builder().setModelPath(a.path.absolutePath).setMaxNumTokens(a.tokens).setDelegate(a.delegate).build())
        dm.use {
            val texts = listOf("김밥천국 강남점 카드 결제 영수증 합계 12,000원", "다음 주 제주도 3박 4일 일정, 한라산 등반", "주간 회의록: 신규 고객 온보딩 일정 조율")
            val conds = listOf(Decisions.hypothesis("영수증"), Decisions.hypothesis("여행"), Decisions.hypothesis("업무"))
            val crit = linkedMapOf("지출" to "영수증, 결제", "여행" to "여행 계획, 숙소", "업무" to "회사 일, 회의")
            val choiceQ = ChoiceQuestion(criteria = crit)
            for (t in texts) {
                val typed = conds.map { c -> "%.4f".format(dm.evaluate(t, BooleanQuestion(c)).probabilityTrue) }
                val tc = dm.evaluate(t, choiceQ).probabilities.mapValues { "%.4f".format(it.value) }
                val qs = JSONObject()
                conds.forEachIndexed { i, c -> qs.put("b$i", JSONObject().put("type", "noul").put("condition", c)) }
                qs.put("c", JSONObject().put("type", "choice").put("criteria", JSONObject(crit as Map<*, *>)))
                val out = dm.evaluateJson(JSONObject().put("state", t).put("questions", qs).toString())
                Log.i(TAG, "check typed=$typed choice=$tc\n json=$out")
            }
            for (field in listOf("rubric", "levels", "criteria")) {
                val levels = JSONArray(listOf("1만원 미만", "1만~10만원", "10만원 이상"))
                val q = JSONObject().put("type", "score").put("instructions", "결제 금액").put(field, levels)
                val out = runCatching { dm.evaluateJson(JSONObject().put("state", texts[0]).put("questions", JSONObject().put("s", q)).toString()) }
                Log.i(TAG, "score field $field: ${out.getOrElse { "ERR " + it.message }}")
            }
            val typedScore = dm.evaluate(texts[0], com.google.mediapipe.tasks.decision.ScoreQuestion(rubric = listOf("1만원 미만", "1만~10만원", "10만원 이상"), instructions = "결제 금액"))
            Log.i(TAG, "score typed: $typedScore")
        }
        Log.i(TAG, "${a.name} done")
    }

    /** One evaluateJson per note with every tag as a boolean question plus a topic choice: output shape and time. */
    private fun jsonProbe(context: Context, a: Args) {
        val eval = JSONObject(context.assets.open("decision-eval.json").bufferedReader().readText())
        val tags = eval.getJSONObject("tags")
        val questions = JSONObject()
        val criteria = JSONObject()
        for (k in tags.keys()) {
            questions.put(k, JSONObject().put("type", "noul").put("condition", Decisions.hypothesis(k, tags.getString(k))).put("threshold", 0.5))
            criteria.put(k, tags.getString(k))
        }
        criteria.put(NONE, "위 어느 것에도 해당하지 않음")
        questions.put("topic", JSONObject().put("type", "choice").put("criteria", criteria))
        var t = System.nanoTime()
        DecisionMaker.createFromOptions(context, DecisionMakerOptions.builder().setModelPath(a.path.absolutePath).setMaxNumTokens(a.tokens).setDelegate(a.delegate).build()).use { dm ->
            Log.i(TAG, "json load ${ms(t)} ms")
            t = System.nanoTime(); dm.prewarmJson(JSONObject().put("state", "").put("questions", questions).toString()); Log.i(TAG, "json prewarm ${ms(t)} ms")
            val notes = eval.getJSONArray("notes")
            for (i in 0 until 6) {
                val req = JSONObject().put("state", notes.getJSONObject(i).getString("text")).put("questions", questions).toString()
                t = System.nanoTime(); val out = dm.evaluateJson(req); val took = ms(t)
                Log.i(TAG, "json note $i: $took ms (11 questions) ${out.take(700)}")
            }
        }
        Log.i(TAG, "${a.name} done")
    }

    private companion object {
        const val TAG = "DecideSpike"
        const val NONE = "none"
        fun ms(start: Long) = (System.nanoTime() - start) / 1_000_000
    }
}

/** Texts about nothing in particular, for a question's baseline. */
private val NEUTRAL = listOf("메모", "오늘 있었던 일을 간단히 적어 둔다.", "나중에 다시 볼 내용.", "A short note.")
