from kafka import KafkaProducer
import json

def send_to_kafka(df):
    producer = KafkaProducer(
        bootstrap_servers='localhost:29092',
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )

    for _, row in df.iterrows():
        producer.send("raw-data-topic", row.to_dict())

    producer.flush()
    producer.close()
    print("Data sent to Kafka")