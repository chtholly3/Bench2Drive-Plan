"""Optional padding-marker bridge for an unmodified LlamaFactory installation.

No network or optimizer changes. The converter retains our trajectory padding
marker, and the SFT processor masks only padded assistant-content tokens. An
installation already supporting the marker is left untouched.
"""
import inspect
from collections import defaultdict,deque


def install():
    from llamafactory.data.converter import AlpacaDatasetConverter
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    if 'traj_pad_start_char' in inspect.signature(SupervisedDatasetProcessor._encode_data_example).parameters:
        return 'upstream already supports trajectory padding'
    old_convert=AlpacaDatasetConverter.__call__
    def convert(self,example):
        result=old_convert(self,example)
        result['_traj_pad_start_char']=example.get('traj_pad_start_char',-1)
        return result
    AlpacaDatasetConverter.__call__=convert
    old_preprocess=SupervisedDatasetProcessor.preprocess_dataset
    old_encode=SupervisedDatasetProcessor._encode_data_example
    def preprocess(self,examples):
        markers=defaultdict(deque)
        for response,marker in zip(examples['_response'],examples.get('_traj_pad_start_char',[-1]*len(examples['_response']))):
            if len(response)==1:markers[response[0]['content']].append(marker)
        self._b2d_padding_markers=markers
        try:return old_preprocess(self,examples)
        finally:del self._b2d_padding_markers
    def encode(self,*args,**kwargs):
        input_ids,labels=old_encode(self,*args,**kwargs)
        response=kwargs.get('response',args[1] if len(args)>1 else None)
        if not response or len(response)!=1:return input_ids,labels
        text=response[0]['content'];queue=self._b2d_padding_markers.get(text)
        marker=queue.popleft() if queue else -1
        if marker<0:return input_ids,labels
        encoded=self.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        content=encoded['input_ids'];offsets=encoded['offset_mapping']
        if not content:return input_ids,labels
        prefix=content[:min(8,len(content))]
        starts=[i for i in range(len(input_ids)-len(prefix)+1) if input_ids[i:i+len(prefix)]==prefix]
        if not starts:raise ValueError('Cannot align assistant trajectory tokens for padding masking.')
        start=starts[-1]
        for i,(char_start,_) in enumerate(offsets):
            if char_start>=marker and start+i<len(labels):labels[start+i]=-100
        return input_ids,labels
    SupervisedDatasetProcessor.preprocess_dataset=preprocess
    SupervisedDatasetProcessor._encode_data_example=encode
    return 'installed trajectory padding data bridge'
