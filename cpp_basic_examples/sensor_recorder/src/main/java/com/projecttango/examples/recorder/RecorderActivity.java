package com.projecttango.examples.recorder;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.content.ServiceConnection;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.SystemClock;
import android.text.format.DateUtils;
import android.text.format.Formatter;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import com.projecttango.examples.cpp.util.TangoInitializationHelper;

import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.UUID;

public final class RecorderActivity extends Activity implements SensorEventListener {
    private static final int DATASET_REQUEST = 1;
    private static final int COLOR_JPEG_QUALITY = 75;
    private static final int IMU_PERIOD_US = 5000;
    private static final String DATASET_PERMISSION = "DATASET_PERMISSION";
    private static final String[] STREAM_NAMES = {
        "Fisheye", "Color", "Depth", "Accelerometer", "Gyroscope"
    };
    private final Handler ui = new Handler();
    private final Object imuLock = new Object();
    private TextView status;
    private TextView storage;
    private TextView streamStats;
    private TextView details;
    private Button recordButton;
    private SensorManager sensors;
    private HandlerThread sensorThread;
    private BufferedWriter imu;
    private String imuError;
    private long accelerometerCount;
    private long gyroscopeCount;
    private File session;
    private long started;
    private long previousUpdate;
    private long[] previousCounts = new long[STREAM_NAMES.length];
    private boolean bound;
    private boolean nativeStarted;
    private boolean startRequested;
    private boolean saving;
    private boolean permissionPending;
    private boolean datasetAllowed;
    private boolean permissionChecked;
    private boolean visible;
    private boolean libraryLoaded;

    private static native String nativeStart(IBinder binder, String path, boolean dataset);
    private static native String nativeStop();
    private static native String nativeStatus();
    private static native long[] nativeCounts();

    // Runs on the native writer thread after resizing the source frame.
    private static byte[] encodeColorJpeg(byte[] pixels, boolean rgba, int width, int height) {
        ByteArrayOutputStream jpeg = new ByteArrayOutputStream();
        if (!rgba) {
            YuvImage image = new YuvImage(pixels, ImageFormat.NV21, width, height, null);
            return image.compressToJpeg(new Rect(0, 0, width, height), COLOR_JPEG_QUALITY, jpeg)
                    ? jpeg.toByteArray() : null;
        }

        int[] colors = new int[width * height];
        for (int i = 0; i < colors.length; ++i) {
            int offset = 4 * i;
            colors[i] = 0xff000000 | ((pixels[offset] & 0xff) << 16)
                    | ((pixels[offset + 1] & 0xff) << 8) | (pixels[offset + 2] & 0xff);
        }
        Bitmap bitmap = Bitmap.createBitmap(colors, width, height, Bitmap.Config.ARGB_8888);
        try {
            return bitmap.compress(Bitmap.CompressFormat.JPEG, COLOR_JPEG_QUALITY, jpeg)
                    ? jpeg.toByteArray() : null;
        } finally {
            bitmap.recycle();
        }
    }

    private final ServiceConnection connection = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName name, IBinder binder) {
            if (!visible || !startRequested || !bound) {
                return;
            }
            try {
                openImu();
                String error = nativeStart(binder, session.getAbsolutePath(), datasetAllowed);
                if (error != null) {
                    finishRecording(error);
                    return;
                }
                nativeStarted = true;
                started = SystemClock.elapsedRealtime();
                previousUpdate = started;
                status.setText("Recording");
                ui.postDelayed(update, 1000);
            } catch (IOException | RuntimeException error) {
                finishRecording(error.getMessage());
            }
        }

        @Override public void onServiceDisconnected(ComponentName name) {
            finishRecording("Tango service disconnected");
        }
    };

    private final Runnable update = new Runnable() {
        @Override public void run() {
            if (!nativeStarted) {
                return;
            }
            String failure;
            synchronized (imuLock) {
                failure = imuError;
            }
            if (failure != null) {
                finishRecording("IMU write failed");
                return;
            }
            updateStats(true, nativeStatus());
            ui.postDelayed(this, 1000);
        }
    };

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        sensors = (SensorManager) getSystemService(SENSOR_SERVICE);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        int padding = (int) (24 * getResources().getDisplayMetrics().density);
        content.setPadding(padding, padding, padding, padding);
        status = new TextView(this);
        status.setTextSize(24);
        status.setText("Ready to record");
        content.addView(status);
        recordButton = new Button(this);
        recordButton.setText("Start recording");
        recordButton.setOnClickListener(view -> {
            if (startRequested) {
                finishRecording(null);
            } else {
                startRequested = true;
                permissionChecked = false;
                session = null;
                started = 0;
                previousCounts = new long[STREAM_NAMES.length];
                synchronized (imuLock) {
                    imuError = null;
                    accelerometerCount = 0;
                    gyroscopeCount = 0;
                }
                updateStats(false, "");
                getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                recordButton.setText("Stop and save");
                status.setText("Preparing recording…");
                startWhenReady();
            }
        });
        content.addView(recordButton);
        storage = new TextView(this);
        storage.setTextSize(18);
        content.addView(storage);
        streamStats = new TextView(this);
        streamStats.setTextSize(16);
        streamStats.setPadding(0, padding / 2, 0, padding / 2);
        content.addView(streamStats);
        details = new TextView(this);
        content.addView(details);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(content);
        setContentView(scroll);
        updateStats(false, "");
        try {
            TangoInitializationHelper.loadTangoSharedLibrary();
            System.loadLibrary("tango_sensor_recorder");
            libraryLoaded = true;
        } catch (UnsatisfiedLinkError error) {
            status.setText("Tango native libraries are unavailable: " + error.getMessage());
            recordButton.setEnabled(false);
        }
    }

    @Override protected void onResume() {
        super.onResume();
        visible = true;
        startWhenReady();
    }

    private void startWhenReady() {
        if (!visible || !libraryLoaded || !startRequested || bound || saving || permissionPending) {
            return;
        }
        if (!permissionChecked && Build.VERSION.SDK_INT >= 24) {
            permissionChecked = true;
            datasetAllowed = hasDatasetPermission();
            if (!datasetAllowed && requestDatasetPermission()) {
                status.setText("Waiting for Tango dataset permission…");
                return;
            }
        }
        status.setText("Connecting to Tango…");
        try {
            bound = TangoInitializationHelper.bindTangoService(this, connection);
            if (!bound) {
                finishRecording("Tango service unavailable");
            }
        } catch (RuntimeException error) {
            finishRecording("Cannot connect to Tango: " + error.getMessage());
        }
    }

    private boolean hasDatasetPermission() {
        Uri uri = Uri.parse("content://com.google.atap.tango.PermissionStatusProvider/"
                + DATASET_PERMISSION);
        try (Cursor cursor = getContentResolver().query(uri, null, null, null, null)) {
            return cursor != null;
        } catch (RuntimeException unavailable) {
            return false;
        }
    }

    private boolean requestDatasetPermission() {
        for (String servicePackage : new String[]{"com.google.tango", "com.projecttango.tango"}) {
            Intent intent = new Intent("android.intent.action.REQUEST_TANGO_PERMISSION");
            intent.setPackage(servicePackage);
            intent.putExtra("PERMISSIONTYPE", DATASET_PERMISSION);
            if (intent.resolveActivity(getPackageManager()) != null) {
                permissionPending = true;
                startActivityForResult(intent, DATASET_REQUEST);
                return true;
            }
        }
        return false;
    }

    @Override protected void onActivityResult(int request, int result, Intent intent) {
        super.onActivityResult(request, result, intent);
        if (request == DATASET_REQUEST) {
            permissionPending = false;
            datasetAllowed = result == RESULT_OK || hasDatasetPermission();
            startWhenReady();
        }
    }

    private void openImu() throws IOException {
        session = null;
        Sensor accel = sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        Sensor gyro = sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        if (accel == null || gyro == null) {
            throw new IOException("Accelerometer or gyroscope unavailable");
        }
        File root = new File(Environment.getExternalStorageDirectory(), "TangoRecorder");
        String name = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        session = new File(root, name + "_" + UUID.randomUUID().toString().substring(0, 8));
        if (!session.mkdirs()) {
            throw new IOException("Cannot create " + session);
        }
        if (datasetAllowed && !new File(session, "tango").mkdir()) {
            throw new IOException("Cannot create Tango recording directory");
        }
        SessionMetadata.write(this, session, sensors, accel, gyro, IMU_PERIOD_US);
        synchronized (imuLock) {
            accelerometerCount = 0;
            gyroscopeCount = 0;
            imuError = null;
            imu = new BufferedWriter(new FileWriter(new File(session, "imu.csv")));
            imu.write("timestamp_ns,type,x,y,z\n");
        }
        sensorThread = new HandlerThread("Tango IMU");
        sensorThread.start();
        Handler handler = new Handler(sensorThread.getLooper());
        if (!sensors.registerListener(this, accel, IMU_PERIOD_US, handler)
                || !sensors.registerListener(this, gyro, IMU_PERIOD_US, handler)) {
            throw new IOException("Could not register IMU sensors");
        }
    }

    @Override public void onSensorChanged(SensorEvent event) {
        synchronized (imuLock) {
            if (imu == null || imuError != null) {
                return;
            }
            try {
                int type = event.sensor.getType();
                imu.write(event.timestamp + "," + type + "," + event.values[0] + ","
                        + event.values[1] + "," + event.values[2] + "\n");
                if (type == Sensor.TYPE_ACCELEROMETER) {
                    accelerometerCount++;
                } else {
                    gyroscopeCount++;
                }
            } catch (IOException error) {
                imuError = error.toString();
            }
        }
    }

    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    private static long sessionBytes(File path) {
        if (path.isFile()) {
            return path.length();
        }
        long total = 0;
        File[] entries = path.listFiles();
        if (entries != null) {
            for (File entry : entries) {
                total += sessionBytes(entry);
            }
        }
        return total;
    }

    private void updateStats(boolean live, String note) {
        long now = live ? SystemClock.elapsedRealtime() : previousUpdate;
        long duration = started == 0 ? 0 : now - started;
        long interval = live ? now - previousUpdate : duration;
        long[] counts = new long[STREAM_NAMES.length];
        long[] video = started == 0 ? new long[7] : nativeCounts();
        System.arraycopy(video, 0, counts, 0, 3);
        synchronized (imuLock) {
            counts[3] = accelerometerCount;
            counts[4] = gyroscopeCount;
        }
        storage.setText(DateUtils.formatElapsedTime(duration / 1000)
                + "    " + Formatter.formatFileSize(this, session == null ? 0 : sessionBytes(session)));
        StringBuilder text = new StringBuilder();
        if (started != 0) {
            text.append(live ? "Current rates\n" : "Average rates\n");
        }
        for (int i = 0; i < counts.length; i++) {
            long samples = live ? counts[i] - previousCounts[i] : counts[i];
            boolean pendingFisheye = live && i == 0 && video[6] != 0;
            String rate = interval > 0 && !pendingFisheye
                    ? String.format(Locale.getDefault(), "%.1f Hz", samples * 1000.0 / interval)
                    : "— Hz";
            text.append(STREAM_NAMES[i]).append("    ").append(rate)
                    .append("    ").append(pendingFisheye ? "Tango capture" : Long.toString(counts[i]));
            if (i < 3 && video[i + 3] > 0) {
                text.append("    dropped ").append(video[i + 3]);
            }
            text.append('\n');
        }
        streamStats.setText(text);
        if (live && duration >= 3000 && counts[0] == 0 && video[6] == 0) {
            note += "No live fisheye frames received. Check Tango device support.\n";
        }
        details.setText(note + (session == null ? "" : "\n" + session));
        if (live && interval > 0) {
            previousCounts = counts;
            previousUpdate = now;
        }
    }

    private void finishRecording(String error) {
        if (saving) {
            return;
        }
        startRequested = false;
        ui.removeCallbacks(update);
        boolean finalizeNative = nativeStarted;
        if (finalizeNative) {
            previousUpdate = SystemClock.elapsedRealtime();
        }
        nativeStarted = false;
        sensors.unregisterListener(this);
        if (sensorThread != null) {
            sensorThread.quitSafely();
            sensorThread = null;
        }
        synchronized (imuLock) {
            if (imu != null) {
                try {
                    imu.close();
                } catch (IOException closeError) {
                    imuError = closeError.toString();
                }
                imu = null;
            }
            if (imuError != null) {
                error = "IMU write failed: " + imuError;
            }
        }
        final String message = error;
        if (finalizeNative) {
            saving = true;
            recordButton.setEnabled(false);
            status.setText("Saving recording…");
            new Thread(() -> {
                String summary = nativeStop();
                ui.post(() -> showFinished(message, summary));
            }, "Tango finalize").start();
        } else {
            showFinished(message, "");
        }
    }

    private void showFinished(String error, String summary) {
        if (bound) {
            unbindService(connection);
            bound = false;
        }
        saving = false;
        status.setText(error == null ? "Recording stopped" : error);
        recordButton.setText("Start recording");
        recordButton.setEnabled(true);
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        updateStats(false, summary);
    }

    @Override protected void onPause() {
        visible = false;
        if (!saving && (bound || nativeStarted)) {
            finishRecording(null);
        }
        super.onPause();
    }
}
