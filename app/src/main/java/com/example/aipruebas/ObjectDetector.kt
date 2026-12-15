package com.example.aipruebas

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

data class Detection(
    val boundingBox: RectF,
    val label: String,
    val confidence: Float
)

class ObjectDetector(private val context: Context) {

    private var interpreter: Interpreter? = null
    private var anchors: Array<FloatArray> = arrayOf()  // [N][4] (ymin,xmin,ymax,xmax), solo se usa si BOXES_ARE_PREDECODED = false

    // Índices de las salidas del modelo. Se determinaron en Python imprimiendo
    // output_details: índice 0 = "Identity" (cajas), índice 1 = "Identity_1"
    // (classification). Verifica en Logcat al arrancar (setup() los imprime) que el
    // orden sea el mismo aquí -- si viene invertido, cambia estas dos constantes.
    private var boxesOutputIndex = 0
    private var classificationOutputIndex = 1

    companion object {
        private const val TAG = "ObjectDetector"
        private const val MODEL_NAME = "efficientdet_trimmed_float32.tflite"

        // ==================== CONFIGURACIÓN (igual que en Python) ====================
        private const val INPUT_SIZE = 512
        private val STRIDES = intArrayOf(8, 16, 32, 64, 128)
        private val ANCHOR_SCALES = floatArrayOf(
            2.0.pow(0.0).toFloat(),
            2.0.pow(1.0 / 3.0).toFloat(),
            2.0.pow(2.0 / 3.0).toFloat(),
        )
        private val ANCHOR_RATIOS = arrayOf(
            floatArrayOf(1.0f, 1.0f),
            floatArrayOf(1.4f, 0.7f),
            floatArrayOf(0.7f, 1.4f),
        )
        private const val ANCHOR_SCALE = 4.0f

        private const val MIN_CONF_THRESHOLD = 0.6f
        private const val NMS_IOU_THRESHOLD = 0.6f

        // true  -> "Identity" ya trae cajas decodificadas en píxeles absolutos (0-511)
        // false -> "Identity" son deltas de regresión crudos (dy,dx,dh,dw), requieren ANCHORS
        // (esto fue lo que se determinó en Python viendo el rango de valores: ~0-511)
        private const val BOXES_ARE_PREDECODED = true

        // Si en Python tuviste que usar raw_boxes_tensor[:, [1,0,3,2]] para que las
        // cajas quedaran bien orientadas, pon esto en true.
        private const val SWAP_BOX_COORDS = false

        // Debe coincidir EXACTAMENTE con classes.json usado en entrenamiento/Python.
        private val CLASS_NAMES = listOf("Trabajo-terminal",
            "Backpack",
            "Bed",
            "Book",
            "Bottle",
            "Chair",
            "Cup",
            "Desk",
            "Keyboard",
            "Laptop",
            "Mouse",
            "Pen",
            "person",
            "thermo flask",
            "tv")

        // Ajusta esto a lo que haya funcionado en Python (ver PREPROCESSING_MODE allá):
        //   "imagenet_bgr" -> (x/255 - mean)/std, orden BGR (default del repo original)
        //   "imagenet_rgb" -> igual pero en orden RGB
        //   "zero_one"     -> x/255, sin mean/std, BGR
        //   "zero_one_rgb" -> x/255, sin mean/std, RGB
        //   "raw_255"      -> valores de píxel crudos 0-255, sin normalización
        private const val PREPROCESSING_MODE = "imagenet_rgb"

        private val MEAN_BGR = floatArrayOf(0.406f, 0.456f, 0.485f)
        private val STD_BGR = floatArrayOf(0.225f, 0.224f, 0.229f)
        private val MEAN_RGB = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD_RGB = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    // ==================== SETUP ====================

    fun setup() {
        try {
            val assetsList = context.assets.list("")
            Log.d(TAG, "Archivos en assets: ${assetsList?.joinToString(", ")}")
            if (assetsList?.contains(MODEL_NAME) != true) {
                Log.e(TAG, "ERROR: no se encontró '$MODEL_NAME' en assets/")
                return
            }

            val modelBuffer = loadModelFile()
            val options = Interpreter.Options().apply { setNumThreads(4) }
            val newInterpreter = Interpreter(modelBuffer, options)

            Log.d(TAG, "=== Input details ===")
            for (i in 0 until newInterpreter.inputTensorCount) {
                val t = newInterpreter.getInputTensor(i)
                Log.d(TAG, "  input[$i] name=${t.name()} shape=${t.shape().joinToString()}")
            }
            Log.d(TAG, "=== Output details ===")
            for (i in 0 until newInterpreter.outputTensorCount) {
                val t = newInterpreter.getOutputTensor(i)
                Log.d(TAG, "  output[$i] name=${t.name()} shape=${t.shape().joinToString()}")
            }
            Log.w(
                TAG,
                "Verifica arriba que boxesOutputIndex=$boxesOutputIndex sea el tensor de " +
                    "cajas y classificationOutputIndex=$classificationOutputIndex el de " +
                    "clases -- si no, ajusta esas dos variables."
            )

            anchors = generateAnchors(INPUT_SIZE)
            Log.d(TAG, "Anclas generadas: ${anchors.size}")

            interpreter = newInterpreter
            Log.d(TAG, "✓ Interpreter cargado correctamente.")
        } catch (e: Exception) {
            Log.e(TAG, "Error cargando el modelo", e)
            interpreter = null
        }
    }

    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(MODEL_NAME)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength,
        )
    }

    // ==================== ANCLAS (solo si BOXES_ARE_PREDECODED = false) ====================

    private fun generateAnchors(inputSize: Int): Array<FloatArray> {
        val all = mutableListOf<FloatArray>()
        for (stride in STRIDES) {
            var y = stride / 2f
            while (y < inputSize) {
                var x = stride / 2f
                while (x < inputSize) {
                    for (scale in ANCHOR_SCALES) {
                        for (ratio in ANCHOR_RATIOS) {
                            val baseSize = ANCHOR_SCALE * stride * scale
                            val anchorSizeX = baseSize * ratio[0]
                            val anchorSizeY = baseSize * ratio[1]
                            all.add(
                                floatArrayOf(
                                    y - anchorSizeY / 2f,
                                    x - anchorSizeX / 2f,
                                    y + anchorSizeY / 2f,
                                    x + anchorSizeX / 2f,
                                )
                            )
                        }
                    }
                    x += stride
                }
                y += stride
            }
        }
        return all.toTypedArray()
    }

    /** BBoxTransform: decodifica deltas (dy,dx,dh,dw) usando las anclas. Devuelve (xmin,ymin,xmax,ymax). */
    private fun decodeBoxes(anchors: Array<FloatArray>, regression: Array<FloatArray>): Array<FloatArray> {
        return Array(anchors.size) { i ->
            val a = anchors[i]
            val r = regression[i]
            val yCenterA = (a[0] + a[2]) / 2f
            val xCenterA = (a[1] + a[3]) / 2f
            val ha = a[2] - a[0]
            val wa = a[3] - a[1]

            val dy = r[0]; val dx = r[1]; val dh = r[2]; val dw = r[3]
            val w = exp(dw) * wa
            val h = exp(dh) * ha
            val yCenter = dy * ha + yCenterA
            val xCenter = dx * wa + xCenterA

            floatArrayOf(
                xCenter - w / 2f, yCenter - h / 2f,
                xCenter + w / 2f, yCenter + h / 2f,
            )
        }
    }

    // ==================== PRE-PROCESAMIENTO (letterbox + normalización) ====================

    /** Redimensiona conservando aspect ratio y rellena con negro hasta INPUT_SIZE x INPUT_SIZE,
     * pegado en la esquina superior izquierda -- igual que letterbox() en Python. */
    private fun letterbox(bitmap: Bitmap): Pair<Bitmap, Float> {
        val oldW = bitmap.width
        val oldH = bitmap.height
        val scale = INPUT_SIZE.toFloat() / max(oldW, oldH)
        val newW = (oldW * scale).toInt().coerceAtLeast(1)
        val newH = (oldH * scale).toInt().coerceAtLeast(1)

        val canvasBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.BLACK)
        val scaledBitmap = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
        canvas.drawBitmap(scaledBitmap, 0f, 0f, null)

        return Pair(canvasBitmap, scale)
    }

    private fun bitmapToInputBuffer(letterboxed: Bitmap): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        letterboxed.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        for (pixel in pixels) {
            val r = ((pixel shr 16) and 0xFF).toFloat()
            val g = ((pixel shr 8) and 0xFF).toFloat()
            val b = (pixel and 0xFF).toFloat()

            val c0: Float
            val c1: Float
            val c2: Float
            when (PREPROCESSING_MODE) {
                "imagenet_bgr" -> {
                    c0 = (b / 255f - MEAN_BGR[0]) / STD_BGR[0]
                    c1 = (g / 255f - MEAN_BGR[1]) / STD_BGR[1]
                    c2 = (r / 255f - MEAN_BGR[2]) / STD_BGR[2]
                }
                "imagenet_rgb" -> {
                    c0 = (r / 255f - MEAN_RGB[0]) / STD_RGB[0]
                    c1 = (g / 255f - MEAN_RGB[1]) / STD_RGB[1]
                    c2 = (b / 255f - MEAN_RGB[2]) / STD_RGB[2]
                }
                "zero_one" -> {
                    c0 = b / 255f; c1 = g / 255f; c2 = r / 255f
                }
                "zero_one_rgb" -> {
                    c0 = r / 255f; c1 = g / 255f; c2 = b / 255f
                }
                "raw_255" -> {
                    c0 = b; c1 = g; c2 = r
                }
                else -> throw IllegalStateException("PREPROCESSING_MODE desconocido: $PREPROCESSING_MODE")
            }
            buffer.putFloat(c0)
            buffer.putFloat(c1)
            buffer.putFloat(c2)
        }
        buffer.rewind()
        return buffer
    }

    // ==================== NMS ====================

    private fun computeIoU(a: FloatArray, b: FloatArray): Float {
        val x1 = max(a[0], b[0]); val y1 = max(a[1], b[1])
        val x2 = min(a[2], b[2]); val y2 = min(a[3], b[3])
        val interW = max(0f, x2 - x1); val interH = max(0f, y2 - y1)
        val interArea = interW * interH
        val areaA = max(0f, a[2] - a[0]) * max(0f, a[3] - a[1])
        val areaB = max(0f, b[2] - b[0]) * max(0f, b[3] - b[1])
        val union = areaA + areaB - interArea
        return if (union <= 0f) 0f else interArea / union
    }

    private fun nmsPerClass(
        boxes: List<FloatArray>,
        scores: List<Float>,
        classIds: List<Int>,
        iouThreshold: Float,
    ): List<Int> {
        val keep = mutableListOf<Int>()
        val byClass = classIds.indices.groupBy { classIds[it] }
        for ((_, idxs) in byClass) {
            val sorted = idxs.sortedByDescending { scores[it] }
            val suppressed = BooleanArray(sorted.size)
            for (i in sorted.indices) {
                if (suppressed[i]) continue
                keep.add(sorted[i])
                for (j in i + 1 until sorted.size) {
                    if (suppressed[j]) continue
                    if (computeIoU(boxes[sorted[i]], boxes[sorted[j]]) > iouThreshold) {
                        suppressed[j] = true
                    }
                }
            }
        }
        return keep
    }

    // ==================== DETECCIÓN ====================

    fun detect(bitmap: Bitmap): List<Detection> {
        val currentInterpreter = interpreter ?: run {
            Log.e(TAG, "Interpreter es null, el modelo no se cargó correctamente.")
            return emptyList()
        }

        return try {
            val (letterboxed, scale) = letterbox(bitmap)
            val inputBuffer = bitmapToInputBuffer(letterboxed)

            val numAnchors = if (BOXES_ARE_PREDECODED) {
                currentInterpreter.getOutputTensor(boxesOutputIndex).shape()[1]
            } else {
                anchors.size
            }

            val boxesOutput = Array(1) { Array(numAnchors) { FloatArray(4) } }
            val classOutput = Array(1) { Array(numAnchors) { FloatArray(CLASS_NAMES.size) } }

            val outputs = mapOf<Int, Any>(
                boxesOutputIndex to boxesOutput,
                classificationOutputIndex to classOutput,
            )
            currentInterpreter.runForMultipleInputsOutputs(arrayOf<Any>(inputBuffer), outputs)

            val rawBoxes = boxesOutput[0]
            val classification = classOutput[0]

            val decodedBoxes: Array<FloatArray> = when {
                BOXES_ARE_PREDECODED && SWAP_BOX_COORDS ->
                    Array(rawBoxes.size) { i -> floatArrayOf(rawBoxes[i][1], rawBoxes[i][0], rawBoxes[i][3], rawBoxes[i][2]) }
                BOXES_ARE_PREDECODED -> rawBoxes
                else -> decodeBoxes(anchors, rawBoxes)
            }

            val filteredBoxes = mutableListOf<FloatArray>()
            val filteredScores = mutableListOf<Float>()
            val filteredClasses = mutableListOf<Int>()

            for (i in decodedBoxes.indices) {
                val classProbs = classification[i]
                var bestClass = 0
                var bestScore = classProbs[0]
                for (c in 1 until classProbs.size) {
                    if (classProbs[c] > bestScore) {
                        bestScore = classProbs[c]
                        bestClass = c
                    }
                }
                if (bestScore > MIN_CONF_THRESHOLD) {
                    val box = decodedBoxes[i]
                    val xmin = box[0].coerceIn(0f, INPUT_SIZE.toFloat())
                    val ymin = box[1].coerceIn(0f, INPUT_SIZE.toFloat())
                    val xmax = box[2].coerceIn(0f, INPUT_SIZE.toFloat())
                    val ymax = box[3].coerceIn(0f, INPUT_SIZE.toFloat())
                    if (xmax > xmin && ymax > ymin) {
                        filteredBoxes.add(floatArrayOf(xmin, ymin, xmax, ymax))
                        filteredScores.add(bestScore)
                        filteredClasses.add(bestClass)
                    }
                }
            }

            val keep = nmsPerClass(filteredBoxes, filteredScores, filteredClasses, NMS_IOU_THRESHOLD)

            val detections = mutableListOf<Detection>()
            for (idx in keep) {
                val box = filteredBoxes[idx]
                // Deshace el letterbox: vuelve a las coordenadas del bitmap original
                val boundingBox = RectF(
                    box[0] / scale, box[1] / scale,
                    box[2] / scale, box[3] / scale,
                )
                val classId = filteredClasses[idx]
                val label = if (classId < CLASS_NAMES.size) CLASS_NAMES[classId] else "Unknown"
                detections.add(Detection(boundingBox, label, filteredScores[idx]))
            }

            Log.d(TAG, "Detecciones: ${detections.size}")
            detections
        } catch (e: Exception) {
            Log.e(TAG, "Error durante la detección", e)
            emptyList()
        }
    }
}
