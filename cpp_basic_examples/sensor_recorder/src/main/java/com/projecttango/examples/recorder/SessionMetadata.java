package com.projecttango.examples.recorder;

import android.content.Context;
import android.content.pm.FeatureInfo;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.hardware.Sensor;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.os.Build;
import android.os.SystemClock;
import android.util.DisplayMetrics;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.lang.reflect.Array;
import java.nio.charset.StandardCharsets;

final class SessionMetadata {
    private SessionMetadata() {}

    static void write(Context context, File session, SensorManager sensors,
                      Sensor accel, Sensor gyro, int imuPeriodUs) throws IOException {
        try {
            PackageManager pm = context.getPackageManager();
            JSONObject root = new JSONObject();
            root.put("schema_version", 1);
            root.put("start_unix_ms", System.currentTimeMillis());
            root.put("start_elapsed_realtime_ns", SystemClock.elapsedRealtimeNanos());
            root.put("android_build", build());
            root.put("recorder_package", packageVersion(pm, context.getPackageName()));
            root.put("tango_packages", packages(pm));
            root.put("android_features", features(pm));
            root.put("camera2", cameras(context));
            root.put("android_sensors", allSensors(sensors));
            root.put("recorded_imu", new JSONObject()
                    .put("clock", "Android SensorEvent.timestamp (elapsed realtime nanoseconds)")
                    .put("requested_period_us", imuPeriodUs)
                    .put("accelerometer_units", "m/s^2")
                    .put("gyroscope_units", "rad/s")
                    .put("accelerometer", sensor(accel))
                    .put("gyroscope", sensor(gyro)));
            DisplayMetrics display = context.getResources().getDisplayMetrics();
            root.put("display", new JSONObject().put("width_px", display.widthPixels)
                    .put("height_px", display.heightPixels).put("density_dpi", display.densityDpi));
            File target = new File(session, "device_info.json");
            try (OutputStreamWriter out = new OutputStreamWriter(
                    new FileOutputStream(target), StandardCharsets.UTF_8)) {
                out.write(root.toString(2));
                out.write('\n');
            }
        } catch (JSONException error) {
            throw new IOException("Cannot write device metadata", error);
        }
    }

    private static JSONObject build() throws JSONException {
        JSONObject values = new JSONObject()
                .put("manufacturer", Build.MANUFACTURER).put("brand", Build.BRAND)
                .put("model", Build.MODEL).put("device", Build.DEVICE)
                .put("product", Build.PRODUCT).put("board", Build.BOARD)
                .put("hardware", Build.HARDWARE).put("bootloader", Build.BOOTLOADER)
                .put("radio", Build.getRadioVersion()).put("serial", Build.SERIAL)
                .put("fingerprint", Build.FINGERPRINT).put("build_id", Build.ID)
                .put("display", Build.DISPLAY).put("type", Build.TYPE).put("tags", Build.TAGS)
                .put("build_time_unix_ms", Build.TIME)
                .put("android_release", Build.VERSION.RELEASE).put("sdk_int", Build.VERSION.SDK_INT)
                .put("incremental", Build.VERSION.INCREMENTAL)
                .put("kernel_release", System.getProperty("os.version"))
                .put("available_processors", Runtime.getRuntime().availableProcessors());
        if (Build.VERSION.SDK_INT >= 21) {
            values.put("abis", jsonValue(Build.SUPPORTED_ABIS));
            values.put("abis_32_bit", jsonValue(Build.SUPPORTED_32_BIT_ABIS));
            values.put("abis_64_bit", jsonValue(Build.SUPPORTED_64_BIT_ABIS));
        } else {
            values.put("abis", new JSONArray().put(Build.CPU_ABI).put(Build.CPU_ABI2));
        }
        if (Build.VERSION.SDK_INT >= 23) {
            values.put("security_patch", Build.VERSION.SECURITY_PATCH);
        }
        return values;
    }

    private static JSONArray packages(PackageManager pm) throws JSONException {
        JSONArray packages = new JSONArray();
        for (String name : new String[]{"com.google.tango", "com.projecttango.tango"}) {
            JSONObject info = packageVersion(pm, name);
            if (info != null) {
                packages.put(info);
            }
        }
        return packages;
    }

    private static JSONObject packageVersion(PackageManager pm, String name) throws JSONException {
        try {
            PackageInfo info = pm.getPackageInfo(name, 0);
            return new JSONObject().put("name", name).put("version_name", info.versionName)
                    .put("version_code", info.versionCode);
        } catch (PackageManager.NameNotFoundException unavailable) {
            return null;
        }
    }

    private static JSONArray features(PackageManager pm) throws JSONException {
        JSONArray result = new JSONArray();
        FeatureInfo[] features = pm.getSystemAvailableFeatures();
        if (features != null) {
            for (FeatureInfo feature : features) {
                result.put(feature.name == null
                        ? new JSONObject().put("required_gl_es_version", feature.getGlEsVersion())
                        : feature.name);
            }
        }
        return result;
    }

    private static JSONArray allSensors(SensorManager manager) throws JSONException {
        JSONArray result = new JSONArray();
        for (Sensor sensor : manager.getSensorList(Sensor.TYPE_ALL)) {
            result.put(sensor(sensor));
        }
        return result;
    }

    private static JSONObject sensor(Sensor sensor) throws JSONException {
        JSONObject result = new JSONObject().put("name", sensor.getName())
                .put("vendor", sensor.getVendor()).put("version", sensor.getVersion())
                .put("type", sensor.getType()).put("resolution", jsonValue(sensor.getResolution()))
                .put("maximum_range", jsonValue(sensor.getMaximumRange()))
                .put("power_ma", jsonValue(sensor.getPower()))
                .put("min_delay_us", sensor.getMinDelay())
                .put("fifo_max_events", sensor.getFifoMaxEventCount())
                .put("fifo_reserved_events", sensor.getFifoReservedEventCount());
        if (Build.VERSION.SDK_INT >= 21) {
            result.put("string_type", sensor.getStringType());
            result.put("max_delay_us", sensor.getMaxDelay());
            result.put("reporting_mode", sensor.getReportingMode());
            result.put("wake_up", sensor.isWakeUpSensor());
        }
        return result;
    }

    private static JSONObject cameras(Context context) throws JSONException {
        JSONObject result = new JSONObject();
        if (Build.VERSION.SDK_INT < 21) {
            return result.put("status", "Camera2 unavailable on this Android version");
        }
        try {
            CameraManager manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
            if (manager == null) {
                return result.put("status", "Camera service unavailable");
            }
            for (String id : manager.getCameraIdList()) {
                JSONObject camera = new JSONObject();
                try {
                    CameraCharacteristics info = manager.getCameraCharacteristics(id);
                    for (CameraCharacteristics.Key<?> key : info.getKeys()) {
                        try {
                            camera.put(key.getName(), jsonValue(info.get(key)));
                        } catch (RuntimeException unreadableKey) {
                            camera.put(key.getName(), JSONObject.NULL);
                        }
                    }
                } catch (android.hardware.camera2.CameraAccessException | RuntimeException unavailable) {
                    camera.put("status", unavailable.toString());
                }
                result.put(id, camera);
            }
        } catch (android.hardware.camera2.CameraAccessException | RuntimeException unavailable) {
            result.put("status", unavailable.toString());
        }
        return result;
    }

    private static Object jsonValue(Object value) throws JSONException {
        if (value == null) {
            return JSONObject.NULL;
        }
        if (value instanceof Number) {
            double number = ((Number) value).doubleValue();
            return Double.isNaN(number) || Double.isInfinite(number) ? JSONObject.NULL : value;
        }
        if (value instanceof String || value instanceof Boolean) {
            return value;
        }
        if (value.getClass().isArray()) {
            JSONArray elements = new JSONArray();
            for (int i = 0; i < Array.getLength(value); i++) {
                elements.put(jsonValue(Array.get(value, i)));
            }
            return elements;
        }
        return String.valueOf(value);
    }
}
