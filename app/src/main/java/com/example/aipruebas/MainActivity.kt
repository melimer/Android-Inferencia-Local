package com.example.aipruebas

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaPlayer
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.example.aipruebas.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var objectDetector: ObjectDetector
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var vibrator: Vibrator
    private var mediaPlayer: MediaPlayer? = null

    private var lastDetectionTime = 0L
    private var detectionCount = 0
    private val DETECTION_COOLDOWN = 2000L

    companion object {
        private const val TAG = "ObjectDetection"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vibratorManager = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vibratorManager.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }

        try {
            mediaPlayer = MediaPlayer.create(this, android.provider.Settings.System.DEFAULT_NOTIFICATION_URI)
        } catch (e: Exception) {
            Log.e(TAG, "Error initializing media player", e)
        }

        objectDetector = ObjectDetector(this)
        objectDetector.setup()

        cameraExecutor = Executors.newSingleThreadExecutor()

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS
            )
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .build()
                .also {
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor, ImageAnalyzer())
                }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageAnalyzer
                )

                runOnUiThread {
                    Toast.makeText(this, "Camera started. Point at objects!", Toast.LENGTH_LONG).show()
                }
            } catch (exc: Exception) {
                Log.e(TAG, "Use case binding failed", exc)
            }

        }, ContextCompat.getMainExecutor(this))
    }

    @androidx.annotation.RequiresPermission(Manifest.permission.VIBRATE)
    private fun notifyDetection(detections: List<Detection>) {
        val currentTime = System.currentTimeMillis()

        if (detections.isNotEmpty() && (currentTime - lastDetectionTime) > DETECTION_COOLDOWN) {
            lastDetectionTime = currentTime
            detectionCount++

            // Vibrate
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createOneShot(200, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                @Suppress("DEPRECATION")
                vibrator.vibrate(200)
            }

            try {
                mediaPlayer?.start()
            } catch (e: Exception) {
                Log.e(TAG, "Error playing sound", e)
            }

            val detectionInfo = buildString {
                append("Detected ${detections.size} object(s):\n")
                detections.take(3).forEach { detection ->
                    append("• ${detection.label} (${String.format("%.1f", detection.confidence * 100)}%)\n")
                }
            }

            runOnUiThread {
                Toast.makeText(this, detectionInfo, Toast.LENGTH_SHORT).show()
                Log.d(TAG, "Detection #$detectionCount: $detectionInfo")
            }
        }
    }

    private inner class ImageAnalyzer : ImageAnalysis.Analyzer {
        private var frameCount = 0

        override fun analyze(imageProxy: ImageProxy) {
            frameCount++

            if (frameCount % 30 == 0) {
                Log.d(TAG, "Processing frame #$frameCount...")
            }

            val bitmap = imageProxy.toBitmap()

            if (bitmap != null) {
                val rotatedBitmap = rotateBitmap(bitmap, imageProxy.imageInfo.rotationDegrees)
                val detections = objectDetector.detect(rotatedBitmap)

                Log.d(TAG, "Frame #$frameCount: Found ${detections.size} detections")

                if (detections.isNotEmpty()) {
                    notifyDetection(detections)
                }

                runOnUiThread {
                    binding.overlayView.setDetections(detections, rotatedBitmap.width, rotatedBitmap.height)

                    // Update detection count in UI
                    binding.detectionCountText.text = "Total detections: $detectionCount | Current: ${detections.size}"
                }
            } else {
                Log.w(TAG, "Failed to convert image to bitmap")
            }

            imageProxy.close()
        }

        private fun ImageProxy.toBitmap(): Bitmap? {
            return try {
                val yBuffer = planes[0].buffer
                val uBuffer = planes[1].buffer
                val vBuffer = planes[2].buffer

                val ySize = yBuffer.remaining()
                val uSize = uBuffer.remaining()
                val vSize = vBuffer.remaining()

                val nv21 = ByteArray(ySize + uSize + vSize)

                yBuffer.get(nv21, 0, ySize)
                vBuffer.get(nv21, ySize, vSize)
                uBuffer.get(nv21, ySize + vSize, uSize)

                val yuvImage = android.graphics.YuvImage(
                    nv21, android.graphics.ImageFormat.NV21,
                    width, height, null
                )
                val out = java.io.ByteArrayOutputStream()
                yuvImage.compressToJpeg(
                    android.graphics.Rect(0, 0, width, height),
                    100, out
                )
                val imageBytes = out.toByteArray()
                android.graphics.BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            } catch (e: Exception) {
                Log.e(TAG, "Error converting image to bitmap", e)
                null
            }
        }

        private fun rotateBitmap(bitmap: Bitmap, rotationDegrees: Int): Bitmap {
            val matrix = Matrix()
            matrix.postRotate(rotationDegrees.toFloat())
            return Bitmap.createBitmap(
                bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
            )
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                startCamera()
            } else {
                Toast.makeText(
                    this,
                    "Permissions not granted by the user.",
                    Toast.LENGTH_SHORT
                ).show()
                finish()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        mediaPlayer?.release()
        mediaPlayer = null
    }
}