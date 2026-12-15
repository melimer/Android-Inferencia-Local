package com.example.aipruebas

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.Log
import android.view.View
import kotlin.math.max

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private var detections = listOf<Detection>()
    private var imageWidth: Int = 1
    private var imageHeight: Int = 1

    companion object {
        private const val TAG = "OverlayView"
    }

    private val boxPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 10f
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 56f
        style = Paint.Style.FILL
        isAntiAlias = true
        isFakeBoldText = true
    }

    private val textBackgroundPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.FILL
        alpha = 200
    }

    fun setDetections(detections: List<Detection>, imageWidth: Int, imageHeight: Int) {
        this.detections = detections
        this.imageWidth = imageWidth
        this.imageHeight = imageHeight

        Log.d(TAG, "setDetections called: ${detections.size} detections, image: ${imageWidth}x${imageHeight}, view: ${width}x${height}")

        invalidate()
    }

    fun clear() {
        detections = emptyList()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        if (detections.isEmpty()) {
            return
        }

        val scaleX = width.toFloat() / imageWidth
        val scaleY = height.toFloat() / imageHeight

        Log.d(TAG, "onDraw: Drawing ${detections.size} detections. Scale: $scaleX x $scaleY")

        for ((index, detection) in detections.withIndex()) {
            val bbox = detection.boundingBox

            val scaledBbox = RectF(
                bbox.left * scaleX,
                bbox.top * scaleY,
                bbox.right * scaleX,
                bbox.bottom * scaleY
            )

            Log.d(TAG, "Drawing detection $index: ${detection.label} at $scaledBbox")

            canvas.drawRect(scaledBbox, boxPaint)

            val label = "${detection.label} ${"%.0f".format(detection.confidence * 100)}%"
            val textBounds = android.graphics.Rect()
            textPaint.getTextBounds(label, 0, label.length, textBounds)

            val textX = scaledBbox.left
            val textY = max(scaledBbox.top - 10f, textBounds.height().toFloat())

            val bgRect = RectF(
                textX,
                textY - textBounds.height(),
                textX + textBounds.width() + 20f,
                textY + 10f
            )
            canvas.drawRect(bgRect, textBackgroundPaint)

            canvas.drawText(label, textX + 10f, textY, textPaint)
        }
    }
}