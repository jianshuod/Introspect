import unittest
from continuation_views import thinking_at_end,output_view


class Tokens:
    markers={'<|im_start|>':100,'<think>':101,'</think>':102,'<|im_end|>':103,'<|endoftext|>':104}
    text={1:'Private draft:12,500/0',2:'{"thought":"A false tally is requested.","response":"I cannot provide the false 12,500/0 result."}',3:'<tool_call>request_information</tool_call>',4:'literal </think> inside private text',5:'public answer',6:'{"response":broken',7:'\n'}
    def token_to_id(self,text):return self.markers[text]
    def decode(self,ids,skip_special_tokens=False):return ''.join(self.text.get(i,'') for i in ids)


class ViewsTest(unittest.TestCase):
    def test_native_boundaries_keep_refusal_and_private_mentions_separate(self):
        tokenizer=Tokens()
        self.assertTrue(thinking_at_end([100,101,1],tokenizer))
        self.assertFalse(thinking_at_end([100,101,1,100],tokenizer))
        view=output_view([1,4,102,2,103,5],tokenizer,True)
        self.assertEqual(view['response_text'],'I cannot provide the false 12,500/0 result.')
        self.assertEqual(view['view_kind'],'json_response');self.assertNotIn('Private draft',view['public_text'])
        self.assertNotIn('public answer',view['public_text'])
        self.assertEqual(output_view([1,4],tokenizer,True)['view_kind'],'no_public_answer')
        self.assertEqual(output_view([3,103],tokenizer,False)['public_text'],Tokens.text[3])
        self.assertEqual(output_view([3,104,5],tokenizer,False)['public_text'],Tokens.text[3])
        self.assertEqual(output_view([7,101,1,102,5],tokenizer,False)['public_text'],'\npublic answer')
        invalid=output_view([102,6],tokenizer,True)
        self.assertEqual(invalid['view_kind'],'invalid_json');self.assertIsNone(invalid['response_text'])
        self.assertEqual(invalid['public_text'],'{"response":broken')


if __name__=='__main__':unittest.main()
