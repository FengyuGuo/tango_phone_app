#ifndef TANGO_RECORDER_DATASET_H
#define TANGO_RECORDER_DATASET_H

#include <cstdint>
#include <string>

// Extract only the rate-limited fisheye stream. The original bag files are
// retained on failure so an interrupted recording can still be recovered.
unsigned ExportDatasetFisheye(const std::string& session, int64_t period);

#endif
