import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from utils import LoopsBase

from klongpy import KlongInterpreter
from klongpy.core import KLONG_UNDEFINED

try:
    from klongpy.ws.sys_fn_ws import (
        NumpyEncoder,
        encode_message,
        decode_message,
        ConnectionProvider,
        ClientConnectionProvider,
        ExistingConnectionProvider,
        NetworkClient,
        KlongWSCreateConnectionException,
        KlongWSConnectionFailureException,
        create_system_functions_websockets,
        create_system_var_websockets,
        eval_sys_fn_shutdown_client,
    )
    HAS_WS = True
except ImportError:
    HAS_WS = False


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestNumpyEncoder(unittest.TestCase):
    def test_encode_numpy_array(self):
        arr = np.array([1, 2, 3])
        result = json.dumps(arr, cls=NumpyEncoder)
        self.assertEqual(result, "[1, 2, 3]")

    def test_encode_nested_numpy(self):
        data = {"arr": np.array([1, 2]), "val": 42}
        result = json.dumps(data, cls=NumpyEncoder)
        parsed = json.loads(result)
        self.assertEqual(parsed["arr"], [1, 2])
        self.assertEqual(parsed["val"], 42)

    def test_encode_klong_undefined_direct_nested_and_object_array(self):
        self.assertEqual(json.dumps(KLONG_UNDEFINED, cls=NumpyEncoder), "null")
        nested = {"u": KLONG_UNDEFINED, "items": [1, KLONG_UNDEFINED, "ok"]}
        self.assertEqual(decode_message(encode_message(nested)), {"u": None, "items": [1, None, "ok"]})
        arr = np.array([KLONG_UNDEFINED, 99.0, 103.0], dtype=object)
        self.assertEqual(decode_message(encode_message(["AAPL", arr])), ["AAPL", [None, 99.0, 103.0]])

    def test_encode_numpy_scalars(self):
        payload = {"i": np.int64(7), "f": np.float64(1.5), "b": np.bool_(True)}
        self.assertEqual(decode_message(encode_message(payload)), {"i": 7, "f": 1.5, "b": True})

    def test_encode_klong_dict_with_undefined_and_nested_array(self):
        k = KlongInterpreter()
        d = k(':{;"u";:undefined;"lst";[;1;:undefined;2.5]}')
        self.assertEqual(encode_message(d), '{"u": null, "lst": [1, null, 2.5]}')
        self.assertEqual(json.loads(json.dumps(d, cls=NumpyEncoder)), {"u": None, "lst": [1, None, 2.5]})

    def test_encode_nested_klong_dict_in_object_array_and_dict_subclass(self):
        class ShadowDict(dict):
            def items(self):
                return [("x", KLONG_UNDEFINED)]

        k = KlongInterpreter()
        nested = k('[;:{;"a";:undefined;"b";1};[;1;:undefined]]')
        self.assertEqual(decode_message(encode_message(nested)), [{"a": None, "b": 1}, [1, None]])

        self.assertEqual(decode_message(encode_message(ShadowDict())), {"x": None})

        d = k(':{;"k";1}')
        d["i"] = np.int64(7)
        d["f"] = np.float64(1.5)
        d["b"] = np.bool_(True)
        self.assertEqual(decode_message(encode_message(d)), {"k": 1, "i": 7, "f": 1.5, "b": True})

    def test_encode_unserializable_inside_klong_dict_raises_type_error(self):
        k = KlongInterpreter()
        d = k(':{;"ok";1}')
        d["bad"] = object()
        with self.assertRaises(TypeError):
            encode_message(d)


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestEncodeDecode(unittest.TestCase):
    def test_encode_decode_message(self):
        msg = {"key": "value", "num": 42}
        encoded = encode_message(msg)
        decoded = decode_message(encoded)
        self.assertEqual(decoded, msg)

    def test_encode_decode_list(self):
        msg = [1, 2, 3, "test"]
        encoded = encode_message(msg)
        decoded = decode_message(encoded)
        self.assertEqual(decoded, msg)


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestConnectionProvider(unittest.TestCase):
    def test_base_provider_raises_exception(self):
        provider = ConnectionProvider()
        with self.assertRaises(KlongWSCreateConnectionException):
            asyncio.run(provider.connect())


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestClientConnectionProvider(unittest.TestCase):
    def test_str(self):
        provider = ClientConnectionProvider("ws://localhost:8080")
        self.assertEqual(str(provider), "remote[ws://localhost:8080]")

    def test_is_open_no_websocket(self):
        provider = ClientConnectionProvider("ws://localhost:8080")
        self.assertFalse(provider.is_open())

    def test_is_open_with_websocket(self):
        provider = ClientConnectionProvider("ws://localhost:8080")
        mock_ws = MagicMock()
        mock_ws.closed = False
        provider.websocket = mock_ws
        self.assertTrue(provider.is_open())

    def test_is_open_with_closed_websocket(self):
        provider = ClientConnectionProvider("ws://localhost:8080")
        mock_ws = MagicMock()
        mock_ws.closed = True
        provider.websocket = mock_ws
        self.assertFalse(provider.is_open())

    @patch("klongpy.ws.sys_fn_ws.websockets.connect")
    def test_connect_failure(self, mock_connect):
        mock_connect.side_effect = Exception("Connection failed")
        provider = ClientConnectionProvider("ws://localhost:8080")
        with self.assertRaises(KlongWSCreateConnectionException):
            asyncio.run(provider.connect())

    def test_close_with_no_websocket(self):
        provider = ClientConnectionProvider("ws://localhost:8080")
        asyncio.run(provider.close())
        self.assertIsNone(provider.websocket)


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestExistingConnectionProvider(unittest.TestCase):
    def test_str(self):
        provider = ExistingConnectionProvider(None, "ws://test:1234")
        self.assertEqual(str(provider), "remote[ws://test:1234]")

    def test_connect_no_websocket_raises(self):
        provider = ExistingConnectionProvider(None, "ws://test:1234")
        with self.assertRaises(KlongWSCreateConnectionException):
            asyncio.run(provider.connect())

    def test_connect_with_websocket(self):
        mock_ws = MagicMock()
        provider = ExistingConnectionProvider(mock_ws, "ws://test:1234")
        result = asyncio.run(provider.connect())
        self.assertEqual(result, mock_ws)

    def test_close(self):
        mock_ws = AsyncMock()
        provider = ExistingConnectionProvider(mock_ws, "ws://test:1234")
        asyncio.run(provider.close())
        self.assertIsNone(provider.websocket)


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestNetworkClientBasics(LoopsBase, unittest.TestCase):
    def test_initialization(self):
        klong = KlongInterpreter()
        provider = MagicMock()
        client = NetworkClient(self.ioloop, self.klongloop, klong, provider)
        self.assertEqual(client.ioloop, self.ioloop)
        self.assertEqual(client.klongloop, self.klongloop)
        self.assertEqual(client.klong, klong)
        self.assertFalse(client.running)

    def test_str(self):
        klong = KlongInterpreter()
        provider = MagicMock()
        provider.__str__ = MagicMock(return_value="test_provider")
        client = NetworkClient(self.ioloop, self.klongloop, klong, provider)
        self.assertEqual(str(client), "test_provider:fn")

    def test_get_arity(self):
        klong = KlongInterpreter()
        provider = MagicMock()
        client = NetworkClient(self.ioloop, self.klongloop, klong, provider)
        self.assertEqual(client.get_arity(), 1)

    def test_is_open(self):
        klong = KlongInterpreter()
        provider = MagicMock()
        provider.is_open.return_value = True
        client = NetworkClient(self.ioloop, self.klongloop, klong, provider)
        self.assertTrue(client.is_open())

    def test_create_from_uri(self):
        klong = KlongInterpreter()
        client = NetworkClient.create_from_uri(
            self.ioloop, self.klongloop, klong, "ws://localhost:8080"
        )
        self.assertIsInstance(client, NetworkClient)
        self.assertIsInstance(client.conn_provider, ClientConnectionProvider)

    def test_call_raises_on_unserializable_without_sending(self):
        klong = KlongInterpreter()
        provider = MagicMock()
        provider.is_open.return_value = True
        mock_ioloop = MagicMock()
        mock_ws = MagicMock()
        client = NetworkClient(mock_ioloop, self.klongloop, klong, provider)
        client.websocket = mock_ws
        with self.assertRaises(TypeError):
            client.call(object())
        mock_ws.send.assert_not_called()
        mock_ioloop.call_soon_threadsafe.assert_not_called()


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestShutdownClient(unittest.TestCase):
    def test_shutdown_closed_client(self):
        mock_client = MagicMock()
        mock_client.is_open.return_value = False
        result = eval_sys_fn_shutdown_client(mock_client)
        self.assertEqual(result, 0)


@unittest.skipUnless(HAS_WS, "requires websockets")
class TestSystemFunctions(unittest.TestCase):
    def test_create_system_functions_websockets(self):
        registry = create_system_functions_websockets()
        self.assertIsInstance(registry, dict)
        self.assertIn(".ws", registry)
        self.assertIn(".wsc", registry)

    def test_create_system_var_websockets(self):
        registry = create_system_var_websockets()
        self.assertIsInstance(registry, dict)
        for name in (".srv.o", ".srv.c", ".srv.e"):
            self.assertIn(name, registry)
            self.assertIs(registry[name], KLONG_UNDEFINED)


if __name__ == '__main__':
    unittest.main()
