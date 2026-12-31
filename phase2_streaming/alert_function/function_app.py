import json
import logging
import azure.functions as func
from window_check import check_windows

app = func.FunctionApp()

@app.blob_trigger(arg_name="blob", path="streaming-sink/{name}",
                  connection="AzureWebJobsStorage", source="EventGrid")
def window_alert(blob: func.InputStream):
    text = blob.read().decode("utf-8-sig")
    for result in check_windows(text):
        result["file"] = blob.name
        message = json.dumps(result)
        if result["status"] == "OK":
            logging.info(message)
        else:
            logging.warning(message)
