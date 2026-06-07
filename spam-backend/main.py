from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
from keras.layers import TFSMLayer
from fastapi.middleware.cors import CORSMiddleware

app=FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
model=TFSMLayer("spam_model",call_endpoint="serving_default")

@app.get("/model-info")
def model_info():
    return{"loaded":True}
def home():
    return{
       "message":"Spam Detector API Running"
    }
class EmailRequest(BaseModel):
     text:str


@app.post("/predict")
def predict(data: EmailRequest):
    output=model(tf.constant([data.text]))

    score=float(output["output_0"].numpy()[0][0])

    prediction="SPAM" if score>0.5 else "HAM"

    return{
        "prediction":prediction 
             
    }
    
          
