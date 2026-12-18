import json
import unittest

import line_roles_wrapping as w


class Wrapper(unittest.TestCase):
    def test_only_measured_form(self):
        literal = json.dumps(dict.fromkeys(w.trial.prompts.FIELDS,None),ensure_ascii=False)
        quoted = w.OPEN+literal+w.CLOSE
        x = dict(text=quoted, stopped=True, tokens=23)
        self.assertEqual(w.diagnostic(x), (True,dict(x,text=literal)))
        self.assertEqual(x["text"],quoted)
        for y in (dict(x,stopped=False),dict(x,text=literal),dict(x,text=quoted+"\n"),
                  dict(x,text=w.OPEN+"{}"+w.CLOSE),dict(x,text=quoted.replace("json","")),
                  dict(x,text=quoted+quoted),dict(x,text=w.OPEN+quoted+w.CLOSE)):
            self.assertEqual(w.diagnostic(y), (False,y))
