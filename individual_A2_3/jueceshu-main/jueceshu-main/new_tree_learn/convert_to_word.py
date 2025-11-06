"""
将 Markdown 报告转换为 Word 文档
"""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

def markdown_to_word(md_file, docx_file):
    """
    将 Markdown 文件转换为 Word 文档
    """
    # 读取 Markdown 文件
    with open(md_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 创建 Word 文档
    doc = Document()
    
    # 设置中文字体
    def set_chinese_font(run):
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    
    lines = content.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # 跳过空行
        if not line:
            i += 1
            continue
        
        # 处理标题
        if line.startswith('# '):
            # 一级标题
            p = doc.add_heading(line[2:], level=1)
            for run in p.runs:
                set_chinese_font(run)
                run.font.size = Pt(18)
                run.bold = True
        elif line.startswith('## '):
            # 二级标题
            p = doc.add_heading(line[3:], level=2)
            for run in p.runs:
                set_chinese_font(run)
                run.font.size = Pt(16)
                run.bold = True
        elif line.startswith('### '):
            # 三级标题
            p = doc.add_heading(line[4:], level=3)
            for run in p.runs:
                set_chinese_font(run)
                run.font.size = Pt(14)
                run.bold = True
        elif line.startswith('#### '):
            # 四级标题
            p = doc.add_heading(line[5:], level=4)
            for run in p.runs:
                set_chinese_font(run)
                run.font.size = Pt(12)
                run.bold = True
        elif line.startswith('---'):
            # 水平线
            p = doc.add_paragraph()
            p.add_run('_' * 50)
        elif line.startswith('|') and '|' in line[1:]:
            # 表格
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                table_lines.append(lines[i].strip())
                i += 1
            i -= 1  # 回退一步
            
            if len(table_lines) >= 2:
                # 解析表头
                headers = [cell.strip() for cell in table_lines[0].split('|')[1:-1]]
                # 跳过分隔行
                data_rows = []
                for row_line in table_lines[2:]:
                    if row_line.strip().startswith('|'):
                        row_data = [cell.strip() for cell in row_line.split('|')[1:-1]]
                        data_rows.append(row_data)
                
                # 创建表格
                if headers:
                    table = doc.add_table(rows=1, cols=len(headers))
                    table.style = 'Light Grid Accent 1'
                    
                    # 添加表头
                    header_cells = table.rows[0].cells
                    for j, header in enumerate(headers):
                        header_cells[j].text = header
                        for paragraph in header_cells[j].paragraphs:
                            for run in paragraph.runs:
                                set_chinese_font(run)
                                run.bold = True
                    
                    # 添加数据行
                    for row_data in data_rows:
                        if len(row_data) == len(headers):
                            row_cells = table.add_row().cells
                            for j, data in enumerate(row_data):
                                row_cells[j].text = data
                                for paragraph in row_cells[j].paragraphs:
                                    for run in paragraph.runs:
                                        set_chinese_font(run)
        elif line.startswith('```'):
            # 代码块
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            
            # 添加代码段落
            p = doc.add_paragraph()
            p.style = 'No Spacing'
            run = p.add_run('\n'.join(code_lines))
            set_chinese_font(run)
            run.font.name = 'Consolas'
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0, 0, 128)  # 深蓝色
            
            # 添加代码块背景（通过段落格式）
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
        elif line.startswith('- ') or line.startswith('* '):
            # 列表项
            p = doc.add_paragraph(line[2:], style='List Bullet')
            for run in p.runs:
                set_chinese_font(run)
        elif re.match(r'^\d+\.\s', line):
            # 有序列表
            p = doc.add_paragraph(line, style='List Number')
            for run in p.runs:
                set_chinese_font(run)
        elif line.startswith('**') and line.endswith('**'):
            # 粗体文本
            p = doc.add_paragraph()
            run = p.add_run(line[2:-2])
            set_chinese_font(run)
            run.bold = True
        else:
            # 普通段落
            # 处理行内格式
            p = doc.add_paragraph()
            
            # 处理粗体、代码等格式
            parts = re.split(r'(\*\*.*?\*\*|`.*?`|\$.*?\$)', line)
            for part in parts:
                if part.startswith('**') and part.endswith('**'):
                    run = p.add_run(part[2:-2])
                    set_chinese_font(run)
                    run.bold = True
                elif part.startswith('`') and part.endswith('`'):
                    run = p.add_run(part[1:-1])
                    set_chinese_font(run)
                    run.font.name = 'Consolas'
                    run.font.size = Pt(10)
                    run.font.color.rgb = RGBColor(0, 0, 128)
                elif part.startswith('$') and part.endswith('$'):
                    run = p.add_run(part)
                    set_chinese_font(run)
                    run.italic = True
                else:
                    run = p.add_run(part)
                    set_chinese_font(run)
        
        i += 1
    
    # 保存文档
    doc.save(docx_file)
    print(f"成功将 {md_file} 转换为 {docx_file}")

if __name__ == "__main__":
    import sys
    import os
    
    # 转换两个报告文件
    files_to_convert = [
        ('Programming_Assignment_2_Report.md', '作业二报告.docx'),
        ('Assignment_2_详细分析.md', '作业二详细分析.docx')
    ]
    
    for md_file, docx_file in files_to_convert:
        if os.path.exists(md_file):
            try:
                markdown_to_word(md_file, docx_file)
            except Exception as e:
                print(f"转换 {md_file} 时出错: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"文件不存在: {md_file}")

