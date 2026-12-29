LOCAL_PATH := $(call my-dir)
PROJECT_ROOT := $(LOCAL_PATH)/../../../../..

include $(CLEAR_VARS)
LOCAL_MODULE := tango_sensor_recorder
LOCAL_SRC_FILES := recorder.cc tango_dataset.cc
LOCAL_CPP_FEATURES := exceptions
LOCAL_SHARED_LIBRARIES := tango_client_api tango_support
LOCAL_CPPFLAGS := -std=c++11
LOCAL_LDLIBS := -llog
include $(BUILD_SHARED_LIBRARY)

$(call import-add-path,$(PROJECT_ROOT))
$(call import-module,tango_support)
