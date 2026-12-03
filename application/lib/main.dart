
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
// mobile hosting
// const String apiUrl = 'http://10.0.2.2:5000'; 
const String apiUrl = 'http://127.0.0.1:5000';

void main() {
  runApp(const UstaApp());
}

class UstaApp extends StatelessWidget {
  const UstaApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'أسطى',
      theme: ThemeData(
        colorSchemeSeed: Colors.teal,
        useMaterial3: true,
      ),
      home: const RequestScreen(),
    );
  }
}

class RequestScreen extends StatefulWidget {
  const RequestScreen({super.key});

  @override
  State<RequestScreen> createState() => _RequestScreenState();
}

class _RequestScreenState extends State<RequestScreen> {
  final controller = TextEditingController();

  String? selectedService;
  String result = '';
  bool loading = false;

  // الاتصال بالـ Python API
  Future<void> predict() async {
    if (controller.text.trim().length < 5) {
      setState(() {
        result = 'اكتب وصف المشكلة أولاً';
      });
      return;
    }

    setState(() {
      loading = true;
      result = '';
    });

    try {
      final response = await http.post(
        Uri.parse('$apiUrl/predict'),
        headers: {
          'Content-Type': 'application/json; charset=UTF-8',
        },
        body: jsonEncode({
          'description': controller.text.trim(),
        }),
      );

      final data = jsonDecode(
        utf8.decode(response.bodyBytes),
      );

      if (response.statusCode == 200) {
        setState(() {
          selectedService = data['service'];
          result = 'الخدمة المتوقعة: ${data['service'] ?? data['best_guess']}';
        });
      } else {
        setState(() {
          result = data['error'] ?? 'حدث خطأ';
        });
      }
    } catch (e) {
      setState(() {
        result = 'تعذر الاتصال بالسيرفر';
      });
    }

    setState(() {
      loading = false;
    });
  }

  @override
  void dispose() {
    controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('أسطى'),
        centerTitle: true,
      ),

      body: Padding(
        padding: const EdgeInsets.all(20),

        child: ListView(
          children: [

            const Text(
              'إيه المشكلة؟',
              style: TextStyle(
                fontSize: 24,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 20),

            // الكتابة باللغة العربية
            TextField(
              controller: controller,
              textDirection: TextDirection.rtl,
              textAlign: TextAlign.right,
              keyboardType: TextInputType.multiline,
              maxLines: 4,
              decoration: const InputDecoration(
                hintText: 'اكتب المشكلة هنا...',
                hintTextDirection: TextDirection.rtl,
                border: OutlineInputBorder(),
              ),
            ),

            const SizedBox(height: 20),

            // زر تحليل المشكلة
            FilledButton(
              onPressed: loading ? null : predict,
              child: Text(
                loading ? 'جاري التحليل...' : 'تحديد الخدمة',
              ),
            ),

            const SizedBox(height: 20),

            // نتيجة النموذج
            if (result.isNotEmpty)
              Center(
                child: Text(
                  result,
                  textDirection: TextDirection.rtl,
                  style: const TextStyle(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),

            const SizedBox(height: 20),

            const Text(
              'أو اختار الخدمة بنفسك:',
              textAlign: TextAlign.right,
              style: TextStyle(fontSize: 18),
            ),

            const SizedBox(height: 10),

            Wrap(
              spacing: 10,
              children: [
                serviceButton('سباكة'),
                serviceButton('كهرباء'),
                serviceButton('تكييف'),
              ],
            ),

          ],
        ),
      ),
    );
  }

  Widget serviceButton(String service) {
    return ChoiceChip(
      label: Text(service),
      selected: selectedService == service,
      onSelected: (value) {
        setState(() {
          selectedService = value ? service : null;
        });
      },
    );
  }
}
