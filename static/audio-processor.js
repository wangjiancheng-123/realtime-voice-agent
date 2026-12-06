class AudioProcessor extends AudioWorkletProcessor {

    constructor(options) {

        super();

        this.targetSampleRate =
            options.processorOptions?.targetSampleRate
            || 16000;

        this.resampleRatio =
            sampleRate / this.targetSampleRate;

        this.pendingSamples =
            new Float32Array(0);

        this.readPosition = 0;
    }


    resample(channelData) {

        const combined =
            new Float32Array(
                this.pendingSamples.length
                + channelData.length
            );

        combined.set(
            this.pendingSamples,
            0
        );

        combined.set(
            channelData,
            this.pendingSamples.length
        );

        const output = [];

        while (
            this.readPosition
            < combined.length - 1
        ) {

            const leftIndex =
                Math.floor(
                    this.readPosition
                );

            const fraction =
                this.readPosition
                - leftIndex;

            output.push(
                combined[leftIndex]
                + (
                    combined[leftIndex + 1]
                    - combined[leftIndex]
                )
                * fraction
            );

            this.readPosition +=
                this.resampleRatio;
        }

        const consumed =
            Math.floor(
                this.readPosition
            );

        this.pendingSamples =
            combined.slice(
                consumed
            );

        this.readPosition -=
            consumed;

        return output;
    }

    process(inputs) {

        const input = inputs[0];

        if (
            input &&
            input.length > 0 &&
            input[0]
        ) {

            const channelData =
                this.resample(
                    input[0]
                );

            const pcm16 = new Int16Array(
                channelData.length
            );

            for (
                let i = 0;
                i < channelData.length;
                i++
            ) {

                const sample = Math.max(
                    -1,
                    Math.min(
                        1,
                        channelData[i]
                    )
                );

                if (sample < 0) {

                    pcm16[i] = Math.round(
                        sample * 32768
                    );

                } else {

                    pcm16[i] = Math.round(
                        sample * 32767
                    );
                }
            }

            this.port.postMessage(
                pcm16.buffer,
                [pcm16.buffer]
            );
        }

        return true;
    }
}


registerProcessor(
    "audio-processor",
    AudioProcessor
);
