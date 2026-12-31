################################################################
#   filename: pglMessages.py
#    purpose: Centralized way to give warnings and errors
#         by: JLG
#       date: Jul 26, 2026
################################################################

#############
# Import
#############
import inspect
import re
import sys
from IPython.display import display, HTML
import time
import threading


#################################################################
# messages and warnings
#################################################################

# the list collectWarnings() fills, which can also say whether its warnings are printed
class _pglCollectedWarnings(list):
    quiet = False

class pglMessages:
    # Keep track of oneTimeWarnings
    _oneTimeWarnings = set()

    # Shared configuration for what messages to display
    _verbose = True
    _enabledTypes = None

    @classmethod
    def setVerbose(cls, verbose):
        cls._verbose = bool(verbose)

    @classmethod
    def setEnabledTypes(cls, enabledTypes=None):
        """
        enabledTypes:
            None              -> allow all types
            "debug"           -> allow only debug messages
            {"debug", "info"} -> allow only debug and info messages
            set()             -> allow no types
        """
        if enabledTypes is None:
            cls._enabledTypes = None
        elif isinstance(enabledTypes, str):
            cls._enabledTypes = frozenset({enabledTypes})
        else:
            cls._enabledTypes = frozenset(enabledTypes)

    @classmethod
    def _shouldPrint(cls, messageType, verbose=True):
        # Both global and per-call verbosity must permit output.
        if not cls._verbose or not verbose:
            return False

        return (
            cls._enabledTypes is None
            or messageType in cls._enabledTypes
        )
    
    @classmethod
    def message(cls, msg, format=True, callerNameDepth=None, verbose=True, wrapText=True, emphasize=False, messageType='pgl', highlight=False):
        """
        Print a message, prefixed with the caller's name. emphasize puts +=+= rules
        around it. highlight prints it white on green where the output can show
        colors (a notebook cell, a terminal, a pglLogWindow), and otherwise (e.g. a
        pipeline's log file) like emphasize.
        """
        
        # do not print if the messageType is disabled or verbose is false
        if not cls._shouldPrint(messageType, verbose): return
        
        # FIX - temporary get rid of detailed messages
        if messageType=='detailed': return
        
        # get the callerNameDepth
        if callerNameDepth is None: callerNameDepth = 2
        else:
            # add one (to account for the message call)
            callerNameDepth += 1
            
        # display message, wrapped to lineLength with the caller's name
        prefix = f"({cls.getCallerName(callerNameDepth)}) " if format else ""
        if wrapText: msg = cls.wrapText(msg, firstLineIndent=len(prefix))
        msg = prefix + msg
        if highlight and cls._outputShowsColor():
            # each line on its own, so the background does not run on past the text
            print("\n".join(cls._highlightColor + f" {line} " + "\x1b[0m" for line in msg.split("\n")))
            return
        emphasize = emphasize or highlight
        if emphasize:print(cls.rule("+="))
        print(msg)
        if emphasize:print(cls.rule("+="))

    # width of printed messages, in columns: text wraps to it (with the caller's name) and
    # rules (e.g. the ❌ around warnings, printHeader) span it. While a pglLogWindow is open
    # it is the window's width, updated when the window opens and when it is resized.
    lineLength = 100
    # columns an emoji or other wide character takes (2 in a terminal; a pglLogWindow
    # measures it in its font)
    wideColumns = 2
    # a thread's own width (setThreadWidth), e.g. of a window showing what that thread prints, instead of the two above
    _threadWidth = threading.local()

    # ================================================================
    @classmethod
    def setThreadWidth(cls, width, callerNames=True, wrap=True):
        """
        What this thread prints is as wide as width() says, instead of lineLength and wideColumns: a function
        returning (lineLength, wideColumns), asked each time (so a window showing the thread's output can follow
        its resizing), or None to go back to lineLength and wideColumns. Other threads are not affected.
        callerNames False: its warnings do not start with the caller's name (a window that does not show it), so
        they are wrapped to the width without it. wrap False: its warnings are not broken into lines at the width
        (a window that wraps text to its own width, so a line break never cuts a sentence there); rules still fit it.
        """
        cls._threadWidth.function = width
        cls._threadWidth.callerNames = callerNames or width is None
        cls._threadWidth.wrap = wrap or width is None

    # ================================================================
    # a thread's handler of attention() (setAttentionHandler), e.g. a window showing what that thread prints
    _attentionHandler = threading.local()

    @classmethod
    def setAttentionHandler(cls, handler):
        """
        attention() in this thread calls handler(text), which shows text (e.g. in a dialog) and returns a function
        to call when the block ends (e.g. closing that dialog), or None. handler None: attention() prints instead.
        Other threads are not affected.
        """
        cls._attentionHandler.function = handler

    # ================================================================
    @classmethod
    def attention(cls, text):
        """
        Context manager: while its block runs, text says something someone must do now (e.g. approve a Duo push on
        their phone). This thread's attention handler (setAttentionHandler) shows it, e.g. in a dialog that closes
        by itself when the block ends; without one it is printed, emphasized.

        Example:
            with pglMessages.attention("Check Duo on your phone: approve the push to log in."):
                logIn()
        """
        from contextlib import contextmanager

        @contextmanager
        def attending():
            handler, done = getattr(cls._attentionHandler, "function", None), None
            if handler is not None:
                try: done = handler(text)
                except Exception: handler = None
            if handler is None: cls.print(text, emphasize=True)
            try:
                yield
            finally:
                if callable(done):
                    try: done()
                    except Exception: pass
        return attending()

    # ================================================================
    # a thread's handler of fix() (setFixHandler), e.g. a window showing what that thread prints
    _fixHandler = threading.local()

    @classmethod
    def setFixHandler(cls, handler):
        """
        fix() in this thread calls handler(title, text, commands, actions), which shows them (e.g. in a dialog).
        handler None: fix() prints instead. Other threads are not affected.
        """
        cls._fixHandler.function = handler

    # ================================================================
    @classmethod
    def fix(cls, title, text, commands="", actions=()):
        """
        Say what went wrong and how to fix it: title (what happened, in a line), text (what it means and what to
        do), commands (shell commands to run, shown so they can be copied and pasted) and actions ((label,
        function) pairs: buttons doing part of the fix, e.g. opening a terminal; called with no arguments). This
        thread's fix handler (setFixHandler) shows it, e.g. in a dialog with a button copying the commands;
        without one it is printed (actions left out). Returns at once.

        Example:
            pglMessages.fix("lagavulin refused the login", "Add an SSH key ...", "ssh-keygen -t ed25519 ...")
        """
        handler = getattr(cls._fixHandler, "function", None)
        if handler is not None:
            try:
                handler(title, text, commands, list(actions))
                return
            except Exception:
                pass
        cls.print(title, emphasize=True)
        cls.print(text)
        if commands: cls.print("\n" + commands.rstrip() + "\n")

    # ================================================================
    @classmethod
    def _width(cls):
        """(lineLength, wideColumns) for this thread: its own (setThreadWidth), else the shared ones."""
        function = getattr(cls._threadWidth, "function", None)
        if function is not None:
            try:
                lineLength, wideColumns = function()
                return max(20, int(lineLength)), float(wideColumns)
            except Exception:
                pass
        return cls.lineLength, cls.wideColumns

    # ================================================================
    @classmethod
    def rule(cls, unit="="):
        """unit (e.g. "=", "+=" or "❌") repeated across lineLength columns"""
        return unit * max(1, int(cls._width()[0] // max(cls.columns(unit), 1)))

    # ================================================================
    @classmethod
    def columns(cls, text):
        """Columns text takes in a fixed-width font: emoji and other wide characters take wideColumns, combining marks none"""
        import unicodedata
        width, wideColumns = 0, cls._width()[1]
        for index, character in enumerate(text):
            if character == "\ufe0f" or unicodedata.combining(character): continue
            emoji = index + 1 < len(text) and text[index + 1] == "\ufe0f"
            width += wideColumns if emoji or unicodedata.east_asian_width(character) in ("W", "F") else 1
        return width

    # ANSI white bold text on green, for highlighted messages
    _highlightColor = "\x1b[1;97;42m"

    # ================================================================
    @staticmethod
    def _outputShowsColor():
        """
        Whether printed output can show ANSI colors: a notebook cell (ipykernel) or a
        terminal, also when a pglLogWindow copies it, but not e.g. a log file
        """
        stream = sys.stdout
        stream = getattr(stream, "_stream", stream)
        if type(stream).__module__.startswith("ipykernel"): return True
        try: return bool(stream.isatty())
        except (AttributeError, ValueError): return False

    # ================================================================
    # Status messages: important messages for whoever is watching a run
    # ================================================================
    # callables taking (msg, level, key, emphasize), e.g. an open pglLogWindow, which shows them in its info bar
    _statusListeners = []

    @classmethod
    def status(cls, msg, level=0, key=None, printMessage=True, emphasize=False, callerNameDepth=None, verbose=True, messageType='pgl'):
        """
        An important message for whoever is watching a run, e.g. "Waiting for scanner
        trigger". It is printed like message() and, while a pglLogWindow is open (as
        when pgl.launcher() runs an experiment), also shown in the window's info bar. With
        no window it is just a printed message, so tasks can call it anywhere.
        Showing it costs a queue handoff, so it can be called during a run.

        Args:
            msg (str or None): the message; None clears it (the messages with key,
                or all those without a key)
            level (int): 0 normal, 1 needs attention (yellow), 2 problem (red)
            key (str, optional): messages with the same key replace each other in the
                info bar (e.g. key="trigger"); messages without one roll (the last 3).
                key "state" is the run state line (e.g. "Running", which runs the
                window's elapsed clock) and key "progress" the progress (e.g. "trial
                3 of 40")
            printMessage (bool): False to only show it in the info bar, for frequent
                updates such as trial progress
            emphasize (bool): True to make it stand out: printed white on green (see
                message(highlight=True)) and shown white on green in the info bar
        """
        if printMessage and msg is not None:
            cls.message(msg, callerNameDepth=2 if callerNameDepth is None else callerNameDepth + 1, verbose=verbose, messageType=messageType, highlight=emphasize)
        for listener in list(cls._statusListeners):
            try:
                listener(msg, level, key, emphasize)
            except Exception:
                # a display problem must never stop the caller (e.g. an experiment)
                pass

    # ================================================================
    # Collecting warnings, e.g. to show why an operation failed in a dialog
    # ================================================================
    # lists that warning() appends to, one per active collectWarnings() (thread local)
    _warningCollectors = threading.local()

    @classmethod
    def collectWarnings(cls, quiet=False):
        """
        Context manager that records the warnings shown while it is active (in this
        thread), e.g. to show why a save failed in a dialog. Warnings are still
        printed as usual, unless quiet (e.g. a hint looked up in the background,
        where a database not reached now is no news). Collectors can be nested;
        each gets every warning, and any quiet one keeps them from printing.

        Returns:
            list: filled with the text of each warning as it is shown

        Example:
            with pglMessages.collectWarnings() as warnings:
                sessionID = session.saveRawSession()
            if sessionID is None and warnings:
                pglDialogs.alert("Raw session was not saved", details="\n\n".join(warnings))
        """
        from contextlib import contextmanager

        @contextmanager
        def collecting():
            stack = getattr(cls._warningCollectors, "stack", None)
            if stack is None: stack = cls._warningCollectors.stack = []
            warnings = _pglCollectedWarnings()
            warnings.quiet = bool(quiet)
            stack.append(warnings)
            try: yield warnings
            finally:
                # this collector's own list, by identity: nested collectors get the same warnings, so their lists are
                # equal, and list.remove (which compares by value) would take out an outer collector instead
                for index in range(len(stack) - 1, -1, -1):
                    if stack[index] is warnings:
                        del stack[index]
                        break
        return collecting()

    @classmethod
    def warning(cls, msg, level=2, callerNameDepth=None, verbose=True,wrapText=True, messageType='pgl'):
        
        # do not print if the messageType is disabled or verbose is false
        if level < 1 and not cls._shouldPrint(messageType, verbose): return
        # record it for any active collectWarnings(), and print it unless one of them is quiet
        collectors = getattr(cls._warningCollectors, "stack", None) or []
        for warnings in collectors: warnings.append(str(msg))
        if any(getattr(warnings, "quiet", False) for warnings in collectors): return
        # get the callerNameDepth
        if callerNameDepth is None: callerNameDepth = 2
        else:
            # add one (to account for the formatMessage call)
            callerNameDepth += 1
        
        # display the message            
        if verbose:
            print(cls._formatMessage(msg,level,callerNameDepth,wrapText))
    
    # ================================================================
    @staticmethod
    def formatError(error):
        """
        "ErrorType: message" for an exception, with a hint added when it looks like
        pgl modules were reloaded in a running Python (e.g. by %autoreload or
        importlib.reload): a trait then rejects an object whose class is, by name,
        the class it expects or a subclass of it, because the object and the trait
        come from different versions of the code. Restarting Python fixes that.
        Pass wrapText=False to warning so the message keeps its own lines.

        Example:
            pglMessages.warning(f"Could not run: {pglMessages.formatError(error)}", wrapText=False)
        """
        text = f"{type(error).__name__}: {error}"
        match = re.search(r"expected an? (\w+)(?: or None)?, not the (\w+) at", str(error))
        if match is None: return text
        expected, actual = match.groups()
        # the rejected object's class as pgl defines it now, if it is a pgl class
        isStale = expected == actual
        for module in list(sys.modules.values()):
            if isStale: break
            if not getattr(module, "__name__", "").startswith("pgl"): continue
            candidate = getattr(module, actual, None)
            if isinstance(candidate, type): isStale = expected in [base.__name__ for base in candidate.__mro__]
        if not isStale: return text
        return text + "\n\nTry restarting the kernel."

    @classmethod
    def _formatMessage(cls, msg, level=2, callerNameDepth=2,wrapText=True):
        # callerNameDepth counts back from the function that called _formatMessage
        # (add one for the _formatMessage frame itself)
        callerName = cls.getCallerName(callerNameDepth+1)
        prefix = f"({callerName}) ⚠️ " if level == 0 else f"({callerName}) "
        # a thread whose window leaves out the caller's name (setThreadWidth(callerNames=False)): wrapped without it
        if not getattr(cls._threadWidth, "callerNames", True): prefix = "⚠️ " if level == 0 else ""
        if wrapText and getattr(cls._threadWidth, "wrap", True): msg = cls.wrapText(msg, firstLineIndent=cls.columns(prefix))
        if level == 0:
            msg = f"{prefix}{msg} ⚠️"
        elif level == 1:
            # minor warning: framed like level 2, but with the warning symbol
            msg = cls.rule("⚠️") + "\n" + f"{prefix}{msg}\n" + cls.rule("⚠️")
        elif level == 2:
            msg = cls.rule("❌") + "\n" + f"{prefix}{msg}\n" + cls.rule("❌")
        return(msg)
    
    @classmethod
    def wrapText(cls, msg: str, lineLength: int = None, firstLineIndent: int = 0) -> str:
        """Wrap each existing line independently, preserving explicit newlines.

        Prefer breaking at spaces; split long unbroken strings when needed.
        Preserve blank lines and trailing newlines.
        Normalize Windows and old Mac line endings to newline characters.

        lineLength (default pglMessages.lineLength) is the width of each line.
        firstLineIndent is the room taken on the first line by what is printed
        before msg (e.g. the caller's name), so the first line is that much
        shorter (but keeps at least half of lineLength).
        """
        if not isinstance(msg, str):
            raise TypeError("msg must be a string.")

        if lineLength is None: lineLength = cls._width()[0]
        if type(lineLength) is not int or lineLength <= 0:
            raise ValueError("lineLength must be a positive integer.")

        lines = []
        normalized = msg.replace("\r\n", "\n").replace("\r", "\n")
        # room on the line being filled: the first one shares it with the caller's name
        room = max(lineLength - int(-(-firstLineIndent // 1)), lineLength // 2)

        for originalLine in normalized.split("\n"):
            remaining = originalLine

            while len(remaining) > room:
                breakAt = remaining.rfind(" ", 0, room + 1)

                if breakAt <= 0:
                    lines.append(remaining[:room])
                    remaining = remaining[room:]
                else:
                    lines.append(remaining[:breakAt])
                    remaining = remaining[breakAt + 1:]
                room = lineLength

            lines.append(remaining)
            room = lineLength

        return "\n".join(lines)
        
    @classmethod
    def oneTimeWarning(cls, msg, level=2):
        """
        Print a one-time warning message.

        Args:
            msg (str): The warning message to print.
            level (int, default=2): Severity of warning 
        """
        # check to see if we have already printed this warning
        if msg in cls._oneTimeWarnings:
            return
    
        # add the warning to the set of printed warnings
        cls._oneTimeWarnings.add(msg)
        
        # print the warning
        cls.warning(msg=msg, level=level, callerNameDepth=3)
       
    @classmethod
    def transientWarning(cls, msg, duration=5, level=2):
        """
        Display an HTML message that disappears after a specified duration.
        Only clears this specific message, not the whole cell.
            
        Args:
            message: The message to display
            duration: Time in seconds before the message disappears (default: None))
        """
        # if duration is set, then must use html
        if duration is not None:
            useHTML=True
            
        # Generate a unique display_id
        import uuid
        displayId = str(uuid.uuid4())
        
        # Display with the ID
        display(HTML(cls._formatMessage(msg,callerNameDepth=2,level=level)), display_id=displayId)
        
        # If no duration specified, we're done
        if duration is None:
            return
        
        def clearAfterDelay():
            time.sleep(duration)
            # Update using the display_id directly
            display(HTML(""), display_id=displayId, update=True)
        
        thread = threading.Thread(target=clearAfterDelay)
        thread.daemon = True
        thread.start()

    @classmethod
    def accessibilityWarning(cls):
        accessibilityWarningMessage = ("This app is not authorized for Accessibility input monitoring. No keyboard events will be detected!!" +
                    "  Go to System Settings → Privacy & Security → Accessibility and add this app." +
                    "  If you are running VS Code and it already has permissions granted, try running directly from a terminal with:" +
                    "  /Applications/Visual\\ Studio\\ Code.app/Contents/MacOS/Electron")
        cls.warning(accessibilityWarningMessage)
        
    @staticmethod
    def getCallerName(depth=2):
        """
        depth=1 -> caller of getCallerName()
        depth=2 -> caller of the caller
        etc.
        """
        frame = inspect.currentframe()

        for _ in range(depth):
            frame = frame.f_back

        functionName = frame.f_code.co_name

        runtimeClass = None
        definedClass = None

        # Find runtime class
        if "self" in frame.f_locals:
            obj = frame.f_locals["self"]
            runtimeClass = obj.__class__

        elif "cls" in frame.f_locals:
            obj = frame.f_locals["cls"]
            runtimeClass = obj

        # Find defining class using MRO
        if runtimeClass is not None:
            for cls in runtimeClass.mro():
                if functionName in cls.__dict__:
                    method = cls.__dict__[functionName]

                    if hasattr(method, "__code__"):
                        if method.__code__ is frame.f_code:
                            definedClass = cls
                            break

                    # handle classmethod / staticmethod
                    elif hasattr(method, "__func__"):
                        if method.__func__.__code__ is frame.f_code:
                            definedClass = cls
                            break

        # Format output
        if runtimeClass and definedClass:
            if runtimeClass == definedClass:
                return f"{runtimeClass.__name__}:{functionName}"
            else:
                return f"{runtimeClass.__name__}->{definedClass.__name__}:{functionName}"

        elif runtimeClass:
            return f"{runtimeClass.__name__}:{functionName}"

        else:
            moduleName = frame.f_globals.get("__name__", None)

            if functionName == "<module>":
                if moduleName and moduleName != "__main__":
                    return moduleName.split(".")[-1]
                else:
                    return "<jupyter:script>"
            else:
                if moduleName and moduleName != "__main__":
                    return f"{moduleName.split('.')[-1]}:{functionName}"
                else:
                    return functionName
    #################################################################
    # Print a header
    #################################################################
    @classmethod
    def printHeader(cls, str="", len=None, fillChar="=", messageType='pgl', verbose=True):
        '''
        Print a header with a given string centered, len columns wide (default lineLength)
        '''

        # do not print if the messageType is disabled or verbose is false
        if not cls._shouldPrint(messageType, verbose): return        
        if len is None: len = cls._width()[0]
        
        if str == "":
            print(fillChar * len)
        else:
            print(f" {str} ".center(len, fillChar))

    #################################################################
    # plain print
    #################################################################
    @classmethod
    def print(cls, str="", flush=True, messageType='pgl', verbose=True, emphasize=False, end="\n"):
        # do not print if the messageType is disabled or verbose is false
        if not cls._shouldPrint(messageType, verbose): return        
        
        if emphasize>1:print(cls.rule("✅"))
        elif emphasize:print(cls.rule("+="))
        print(str,flush=flush,end=end)
        if emphasize>1:print(cls.rule("✅"))
        elif emphasize:print(cls.rule("+="))


#################################################################
# Grouped public API help for PGL classes
#################################################################
class pglHelp:
    """Give a class grouped, numbered help on its public API.

    A function joins help by starting its docstring with its category:

        def saveSession(self, ...):
            '''Save: Publish current contents as a derived database checkpoint.

    Every public (non-underscore) function is listed: tagged ones under
    their category and untagged ones under "Other".

    Ordering, both optional:
        A "Help order:" line in the class docstring lists categories in
        display order, e.g. "Help order: Load, Save, Information". Unlisted
        categories follow alphabetically, with "Other" last. A long line
        continues onto the next when it ends with a comma.
        "#n" after a function's category sets its place in that category,
        e.g. "Save #1: Publish ...". Numbered functions come first by
        number; ties and unnumbered functions keep source order.

    help(number),
    help("name"), or help("category") show one function in detail or one
    category. Generic serialization and trait helpers shared by all PGL
    objects are left out.

    Works on the class or an instance: pglSession.help() or session.help().
    """

    # A category is a short capitalized phrase, an optional "#n" order, then ": ".
    _helpTagPattern = re.compile(r"^([A-Z][A-Za-z/& ]{0,30}?)(?:\s+#(\d+))?:\s+(\S.*)$")

    # Framework bases whose public helpers (serialization, lazy loading,
    # trait plumbing) are not part of a class's scientific API.
    _helpFrameworkBases = ("pglHelp", "pglSerialize", "pglTraitSettings", "pglLazyLoad", "pglStateDataSettings", "HasTraits", "HasDescriptors", "object")

    # ==============================================================
    @staticmethod
    def commandLines(rows, width=None):
        """Commands and what each does, [(command, what)], as lines "command  # what" with the comments lined up (at width, else just
        past the longest command), so a copied line runs as it is (the "Use it:" lists objects print, and the help of notebooks
        pglSession.newNotebook writes)."""
        rows = list(rows)
        if not rows: return []
        width = width or max(len(command) for command, _ in rows)
        return [f"{command:<{width}}  # {what}" for command, what in rows]

    # ==============================================================
    @staticmethod
    def printCommands(rows, *, more=None, heading="Use it:"):
        """Print what can be done with an object, as its print() ends: heading, then each (command, what) of rows (commandLines),
        then "More on any of these: help(more)" when more names a command."""
        pglMessages.print(heading)
        for line in pglHelp.commandLines(rows): pglMessages.print(f"  {line}")
        if more: pglMessages.print(f"  More on any of these: help({more})")

    # ==============================================================
    @classmethod
    def help(cls, topic=None):
        """Print the public API grouped by category, or details for one function.

        topic:
            None lists every category with numbered one-line descriptions.
            A number or function name shows that function's usage and full
            description. A category heading, such as "save", lists only
            that category.

        Example:
            session.help()               # everything, numbered
            session.help("save")         # one category
            session.help("saveSession")  # one function in detail
            session.help(3)              # the same, by number
        """
        entries = cls._helpEntries()
        variable = cls._helpVariableName()

        if topic is None:
            summary = cls._helpDocumentation(cls).split("\n")[0]
            pglMessages.printHeader(f"{cls.__name__} help")
            if summary: pglMessages.print(summary)
            for heading in dict.fromkeys(entry["heading"] for entry in entries):
                cls._helpPrintCategory(heading, entries)
            pglMessages.printHeader()
            pglMessages.print(f"Details: {variable}.help(1) or {variable}.help(\"{entries[0]['name'] if entries else 'name'}\"). One category: {variable}.help(\"{entries[0]['heading'].lower() if entries else 'heading'}\").")
            return

        entry = None
        if isinstance(topic, int) and not isinstance(topic, bool) or isinstance(topic, str) and topic.strip().isdigit():
            number = int(topic)
            entry = next((item for item in entries if item["number"] == number), None)
            if entry is None:
                pglMessages.warning(f"{cls.__name__}.help(): there is no entry {number}; entries are numbered 1-{len(entries)}. Use {variable}.help() to list them.")
                return
        elif isinstance(topic, str):
            text = topic.strip().lower()
            headings = list(dict.fromkeys(item["heading"] for item in entries))
            # An exact function name wins; then a heading, matched in full or
            # by one of its words ("matching"); then a name in any case.
            entry = next((item for item in entries if item["name"] == topic.strip()), None)
            heading = None if entry is not None else next((value for value in headings if text == value.lower() or text in value.lower().replace("/", " ").split()), None)
            if heading is not None:
                cls._helpPrintCategory(heading, entries)
                return
            entry = entry or next((item for item in entries if item["name"].lower() == text), None)
            if entry is None:
                pglMessages.warning(f"{cls.__name__}.help(): no function or category named {topic!r}. Categories: {', '.join(headings)}. Use {variable}.help() to list everything.")
                return
        else:
            pglMessages.warning(f"{cls.__name__}.help() takes a number, a function name, or a category heading.")
            return

        cls._helpPrintEntry(entry)

    # ==============================================================
    @classmethod
    def _helpEntries(cls):
        """Return numbered entries for every tagged public function."""
        found = []
        for name in dir(cls):
            if name.startswith("_"): continue
            ownerIndex, owner = next(((index, base) for index, base in enumerate(cls.__mro__) if name in vars(base)), (None, None))
            if owner is None or owner.__name__ in cls._helpFrameworkBases or not owner.__module__.startswith("pgl"): continue
            member = cls._helpMember(name)
            if member is None: continue
            firstLine = member["documentation"].split("\n")[0].strip()
            match = cls._helpTagPattern.match(firstLine)
            if match: heading, number, summary = match.group(1).strip(), match.group(2), match.group(3)
            else: heading, number, summary = "Other", None, firstLine or "(No description.)"
            # Numbered first, then most-derived class and source order.
            line = getattr(getattr(member["function"], "__code__", None), "co_firstlineno", 0)
            rank = (0, int(number)) if number is not None else (1, 0)
            found.append({"heading": heading, "summary": summary, "name": name, "order": (rank, ownerIndex, line), **member})

        # Listed categories in the class's order; the rest alphabetically, Other last.
        sectionOrder = [heading.lower() for heading in cls._helpSectionOrder()]
        def sectionKey(heading):
            if heading.lower() in sectionOrder: return (0, sectionOrder.index(heading.lower()), "")
            return (1, heading == "Other", heading.lower())
        found.sort(key=lambda entry: (sectionKey(entry["heading"]), entry["order"]))
        for number, entry in enumerate(found, 1): entry["number"] = number
        return found

    # ==============================================================
    @classmethod
    def _helpSectionOrder(cls):
        """Read the "Help order:" line from the nearest class docstring that has one."""
        for base in cls.__mro__:
            lines = inspect.cleandoc(vars(base).get("__doc__") or "").splitlines()
            for index, line in enumerate(lines):
                if not line.lower().startswith("help order:"): continue
                text = line.split(":", 1)[1]
                # A trailing comma continues the list on the next line.
                while text.rstrip().endswith(",") and index + 1 < len(lines):
                    index += 1
                    text += lines[index]
                return [item.strip() for item in text.split(",") if item.strip()]
        return []

    # ==============================================================
    @classmethod
    def _helpMember(cls, name):
        """Describe one attribute as a function, class function, or property."""
        owner = next((base for base in cls.__mro__ if name in vars(base)), None)
        if owner is None: return None
        raw = vars(owner)[name]
        if isinstance(raw, property): return {"kind": "property", "function": raw.fget, "dropFirst": True, "documentation": cls._helpDocumentation(raw)}
        if isinstance(raw, (classmethod, staticmethod)): kind, function = "class", raw.__func__
        elif inspect.isfunction(raw): kind, function = "method", raw
        else: return None
        # Instance and class methods drop self/cls from the usage line.
        return {"kind": kind, "function": function, "dropFirst": not isinstance(raw, staticmethod), "documentation": cls._helpDocumentation(function)}

    # ==============================================================
    @staticmethod
    def _helpDocumentation(member):
        return inspect.cleandoc(getattr(member, "__doc__", None) or "")

    # ==============================================================
    @classmethod
    def _helpVariableName(cls):
        """Name the object in usage lines: pglSession -> session, pglMRI -> mri."""
        name = cls.__name__[3:] if cls.__name__.startswith("pgl") else cls.__name__
        return name.lower() if name.isupper() else name[0].lower() + name[1:]

    # ==============================================================
    @classmethod
    def _helpUsage(cls, entry):
        """Build the call line from the real signature, so it never goes stale."""
        prefix = cls.__name__ if entry["kind"] == "class" else cls._helpVariableName()
        if entry["kind"] == "property": return f"{prefix}.{entry['name']}"
        try:
            signature = inspect.signature(entry["function"])
            parameters = list(signature.parameters.values())
            if entry["dropFirst"] and parameters: parameters = parameters[1:]
            text = str(signature.replace(parameters=parameters))
        except (TypeError, ValueError):
            text = "(...)"
        return f"{prefix}.{entry['name']}{text}"

    # ==============================================================
    @classmethod
    def _helpPrintCategory(cls, heading, entries):
        pglMessages.printHeader(heading)
        for entry in (item for item in entries if item["heading"] == heading):
            summary = entry["summary"]
            label = f"{entry['name']} (property)" if entry["kind"] == "property" else entry["name"]
            pglMessages.print(f"{entry['number']:>3}. {label}: {summary}")

    # ==============================================================
    @classmethod
    def _helpPrintEntry(cls, entry):
        pglMessages.printHeader(f"{entry['number']}. {entry['name']} ({entry['heading']})")
        pglMessages.print(f"Usage: {cls._helpUsage(entry)}")
        pglMessages.print()
        lines = entry["documentation"].splitlines() or [""]
        lines[0] = entry["summary"]
        for line in lines:
            pglMessages.print(f"  {line}" if line else "")
        pglMessages.printHeader()
