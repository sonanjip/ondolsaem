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
        )
        // runs longer than a broadcast may (60 s): start the app's activity first so the process stays in the foreground
        thread(name = "decide-spike") {
            try { if (intent.getBooleanExtra("json", false)) jsonProbe(context, args) else Bench(context, args).run() } catch (t: Throwable) { Log.e(TAG, "failed", t) }
        }
    }

    data class Args(val name: String, val engine: String, val path: File, val tokenizer: File?, val tokens: Int, val delegate: DecisionMakerDelegate, val examples: Boolean)

    /** One model behind the two operations the eval needs. */
    private interface Model : AutoCloseable {
        fun yes(text: String, topic: String, description: String): Float
        /** Probability per key of [options] (which ends with [NONE]). */
        fun choose(text: String, options: Map<String, String>): Map<String, Float>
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
        override fun yes(text: String, topic: String, description: String): Float {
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
            val model: Model = if (a.engine == "nli") NliModel(a) else DmModel(context, a, examples)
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
