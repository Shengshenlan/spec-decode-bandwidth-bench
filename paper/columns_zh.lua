-- Pandoc normally uses longtable, which cannot run inside official two-column
-- conference layouts. Use ordinary (possibly double-column) floating tables.
function Table(t)
  local n = #t.colspecs
  local wide = n >= 4
  local env = wide and 'table*' or 'table'
  local fontsize = (n >= 8) and '\\footnotesize' or '\\small'
  local tabsep = (n >= 8) and '2.8pt' or '4pt'
  local spec = (n > 2 and 'l' or 'X') .. string.rep('X', n-1)
  local lines = {
    '\\begin{'..env..'}[t]\\centering'..fontsize,
    '\\setlength{\\tabcolsep}{'..tabsep..'}'
  }
  if #t.caption.long > 0 then
    table.insert(lines, '\\caption{' .. pandoc.write(pandoc.Pandoc(t.caption.long),'latex'):gsub('%s+$','') .. '}')
  end
  table.insert(lines,'\\begin{tabularx}{\\linewidth}{@{}'..spec..'@{}}\\toprule')
  local function add(row)
    local cols={}
    for _,cell in ipairs(row.cells) do
      local tex=pandoc.write(pandoc.Pandoc(cell.contents),'latex'):gsub('%s+$','')
      table.insert(cols,tex)
    end
    table.insert(lines,table.concat(cols,' & ')..' \\\\')
  end
  for _,row in ipairs(t.head.rows) do add(row) end
  table.insert(lines,'\\midrule')
  for _,body in ipairs(t.bodies) do
    for _,row in ipairs(body.head) do add(row) end
    for _,row in ipairs(body.body) do add(row) end
  end
  table.insert(lines,'\\bottomrule\\end{tabularx}\\end{'..env..'}')
  return pandoc.RawBlock('latex',table.concat(lines,'\n'))
end
