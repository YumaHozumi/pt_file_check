import streamlit as st
import torch
import pandas as pd
from typing import Dict, Any, List, Union
import io
import traceback
import types
import sys

# ページ設定
st.set_page_config(
    page_title=".ptファイル構造可視化ツール",
    page_icon="🔍",
    layout="wide"
)

class PTFileAnalyzer:
    def __init__(self):
        self.data = None
        self.file_name = None

    # このメソッドをまるごと差し替えてください
    def _load_with_mock_module(self, buffer, module_name: str):
        """
        見つからないモジュールを一時的にモック化してtorch.loadを実行する。
        クラス自体がイテレートされる特殊なケースにも対応。
        """
        # --- モック（身代わり）の定義 ---
        class MockModule(types.ModuleType):
            def __init__(self, name):
                super().__init__(name)
            
            def __getattr__(self, name):
                # ダミーのクラスを動的に定義する
                class MockClass:
                    def __init__(self, *args, **kwargs):
                        # インスタンス化時の引数はすべて無視する
                        pass
                    
                    # ↓↓↓ この部分が今回の修正の核心 ↓↓↓
                    @classmethod
                    def __iter__(cls):
                        # クラス自体がイテレートされた場合に、
                        # 空のイテレータを返すことでエラーを回避する
                        return iter([])

                # デバッグしやすいように、動的に名前を付ける
                MockClass.__name__ = f'Mocked_{name}'
                return MockClass

        # --- モックを使った読み込み処理 ---
        original_module = sys.modules.get(module_name)
        sys.modules[module_name] = MockModule(module_name)
        
        try:
            # バッファの読み取り位置を先頭に戻す
            buffer.seek(0)
            data = torch.load(buffer, map_location='cpu', weights_only=False)
            return data
        finally:
            # --- 後片付け ---
            # モックを削除し、元の状態に戻す
            if original_module:
                sys.modules[module_name] = original_module
            else:
                del sys.modules[module_name]

    def load_pt_file(self, uploaded_file) -> bool:
        """
        .ptファイルを読み込む。ModuleNotFoundErrorが発生した場合はモックを使って再試行する。
        """
        try:
            bytes_data = uploaded_file.read()
            buffer = io.BytesIO(bytes_data)
            
            # まずは通常の方法で試す
            self.data = torch.load(buffer, map_location='cpu', weights_only=False)
            self.file_name = uploaded_file.name
            return True
        
        except ModuleNotFoundError as e:
            st.warning(f"モジュール '{e.name}' が見つかりませんでした。カスタムクラスの身代わりを作成して再読み込みを試みます。")
            try:
                # エラーになったモジュール名を特定し、モックを使って再試行
                missing_module_name = e.name
                self.data = self._load_with_mock_module(buffer, missing_module_name)
                self.file_name = uploaded_file.name
                st.success("カスタムクラスを含むファイルの読み込みに成功しました。")
                return True
            except Exception as final_e:
                st.error(f"再読み込みに失敗しました: {str(final_e)}")
                return False
                
        except Exception as e:
            st.error(f"ファイルの読み込みに失敗しました: {str(e)}")
            st.info("エラーメッセージに 'weights_only' と表示されている場合、ファイルにTensor以外のデータ(NumPy等)が含まれている可能性があります。")
            return False
    
    def get_data_info(self, obj: Any, path: str = "") -> Dict[str, Any]:
        """
        データの詳細情報を取得
        """
        info = {
            "type": type(obj).__name__,
            "path": path
        }
        
        if isinstance(obj, torch.Tensor):
            info.update({
                "shape": tuple(obj.shape),
                "dtype": str(obj.dtype),
                "device": str(obj.device),
                "data_preview": obj.flatten()[:10].tolist() if obj.numel() > 0 else []
            })
        elif isinstance(obj, dict):
            info.update({
                "keys": list(obj.keys()),
                "count": len(obj)
            })
        elif isinstance(obj, (list, tuple)):
            info.update({
                "count": len(obj),
                "item_types": [type(item).__name__ for item in obj[:5]]  # 最初の5個の型を表示
            })
        elif isinstance(obj, (str, int, float, bool)):
            info.update({
                "value": obj
            })
        else:
            info.update({
                "value": str(obj)
            })
        
        return info
    
    def build_tree_structure(self, obj: Any, path: str = "root") -> Dict[str, Any]:
        """
        ツリー構造を構築
        """
        node = {
            "path": path,
            "type": type(obj).__name__,
            "children": {},
            "data": obj
        }
        
        if isinstance(obj, dict):
            for key, value in obj.items():
                child_path = f"{path}.{key}"
                node["children"][str(key)] = self.build_tree_structure(value, child_path)
        elif isinstance(obj, (list, tuple)) and len(obj) <= 20:  # リストが大きすぎる場合は展開しない
            for i, value in enumerate(obj):
                child_path = f"{path}[{i}]"
                node["children"][f"[{i}]"] = self.build_tree_structure(value, child_path)
        
        return node

def render_tree_node(node: Dict[str, Any], key: str, level: int = 0, parent_key: str = ""):
    """
    ツリーノードを再帰的にレンダリング（階層構造を分かりやすく改善）
    """
    node_key = f"{parent_key}_{key}" if parent_key else key

    # --- 表示テキストとアイコンを定義 ---
    if isinstance(node["data"], dict):
        icon = "📁"
        item_count = len(node['data'])
        display_text = f"{key} (dict: {item_count} {'item' if item_count == 1 else 'items'})"
    elif isinstance(node["data"], torch.Tensor):
        icon = "📄"
        display_text = f"{key} (Tensor: {tuple(node['data'].shape)})"
    elif isinstance(node["data"], (list, tuple)):
        icon = "📦"
        item_count = len(node['data'])
        display_text = f"{key} ({node['type']}: {item_count} {'item' if item_count == 1 else 'items'})"
    else:
        icon = "🔹"
        display_text = f"{key} ({node['type']})"

    # --- 階層表示のためのレイアウト ---
    # 各ノードをコンテナで囲み、インデントとコンテンツ用の列を作成
    # levelに応じてインデント用の列の幅を調整することで「段差」を表現
    indent_cols = [level * 2 + 1, 25]
    
    # st.columnsの第一引数に0以下の値は渡せないので調整
    if indent_cols[0] <= 0:
        indent_cols[0] = 0.1

    _, content_col = st.columns(indent_cols)

    with content_col:
        # コンテンツ列をさらにアイコンとテキストボタンに分ける
        icon_col, text_col = st.columns([1, 15])

        # アイコン列に展開/折りたたみボタンを配置
        with icon_col:
            if node["children"]:
                expand_key = f"expand_{node_key}"
                if expand_key not in st.session_state:
                    st.session_state[expand_key] = False
                
                is_expanded = st.session_state[expand_key]
                toggle_icon = '▼' if is_expanded else '▶'
                
                if st.button(toggle_icon, key=f"toggle_{node_key}"):
                    st.session_state[expand_key] = not st.session_state[expand_key]
                    st.rerun() # 状態変更を即座に反映

        # テキストボタン列にノード情報を表示
        with text_col:
            if st.button(f"{icon} {display_text}", key=f"btn_{node_key}", use_container_width=True):
                st.session_state.selected_node = node
                st.rerun() # 選択を即座に反映

    # --- 子ノードの再帰的描画 ---
    # ノードが展開されている場合、インデントレベルを上げて子ノードを描画
    if node["children"] and st.session_state.get(f"expand_{node_key}", False):
        for child_key, child_node in node["children"].items():
            render_tree_node(child_node, child_key, level + 1, node_key)

def render_detail_view(node: Dict[str, Any], analyzer: PTFileAnalyzer):
    """
    詳細ビューをレンダリング
    """
    if not node:
        st.info("左のツリーから項目を選択してください")
        return
    
    data = node["data"]
    info = analyzer.get_data_info(data, node["path"])
    
    st.subheader(f"詳細情報: {node['path']}")
    
    # データ型別の表示
    if isinstance(data, torch.Tensor):
        st.write("**データ型:** Tensor")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Shape:** {info['shape']}")
            st.write(f"**Dtype:** {info['dtype']}")
        with col2:
            st.write(f"**Device:** {info['device']}")
            st.write(f"**要素数:** {data.numel()}")
        
        st.write("**データプレビュー (最初の10件):**")
        if info['data_preview']:
            preview_df = pd.DataFrame({
                'Index': range(len(info['data_preview'])),
                'Value': info['data_preview']
            })
            st.dataframe(preview_df, hide_index=True)
        else:
            st.write("データが空です")
            
    elif isinstance(data, dict):
        st.write("**データ型:** Dictionary")
        st.write(f"**要素数:** {info['count']}")
        st.write("**キー一覧:**")
        
        if info['keys']:
            keys_df = pd.DataFrame({
                'Key': info['keys'],
                'Type': [type(data[key]).__name__ for key in info['keys']]
            })
            st.dataframe(keys_df, hide_index=True)
        
    elif isinstance(data, (list, tuple)):
        st.write(f"**データ型:** {info['type']}")
        st.write(f"**要素数:** {info['count']}")
        if 'item_types' in info:
            st.write("**要素の型 (最初の5件):**")
            types_df = pd.DataFrame({
                'Index': range(len(info['item_types'])),
                'Type': info['item_types']
            })
            st.dataframe(types_df, hide_index=True)
    
    else:
        st.write(f"**データ型:** {info['type']}")
        st.write(f"**値:** {info['value']}")

def main():
    st.title("🔍 .ptファイル構造可視化ツール")
    st.markdown("PyTorchの`.pt`ファイルの内部構造を可視化します")
    
    # セッション状態の初期化
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = PTFileAnalyzer()
    if 'selected_node' not in st.session_state:
        st.session_state.selected_node = None
    if 'tree_structure' not in st.session_state:
        st.session_state.tree_structure = None
    
    # ファイルアップロード
    st.sidebar.header("ファイル読み込み")
    uploaded_file = st.sidebar.file_uploader(
        "ここに.ptファイルをドラッグ＆ドロップ",
        type=['pt', 'pth'],
        help=".ptまたは.pthファイルを選択してください"
    )
    
    if uploaded_file is not None:
        if st.session_state.analyzer.file_name != uploaded_file.name:
            # 新しいファイルが読み込まれた場合
            if st.session_state.analyzer.load_pt_file(uploaded_file):
                st.session_state.tree_structure = st.session_state.analyzer.build_tree_structure(
                    st.session_state.analyzer.data
                )
                st.session_state.selected_node = None
                st.success(f"ファイル '{uploaded_file.name}' を読み込みました")
    
    if st.session_state.tree_structure is not None:
        # メインレイアウト（2ペイン）
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.header("📂 構造ツリー")
            st.markdown("---")
            try:
                render_tree_node(st.session_state.tree_structure, "root")
            except Exception as e:
                st.error(f"ツリー表示エラー: {str(e)}")
        
        with col2:
            st.header("📋 詳細ビュー")
            st.markdown("---")
            try:
                render_detail_view(st.session_state.selected_node, st.session_state.analyzer)
            except Exception as e:
                st.error(f"詳細表示エラー: {str(e)}")
                st.write("エラー詳細:", traceback.format_exc())
    else:
        st.info("左のサイドバーから.ptファイルを読み込んでください")

if __name__ == "__main__":
    main()
